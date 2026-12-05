import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import faiss
from google import genai
from google.genai import types
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from app.config import ARTIFACTS_DIR, KNOWLEDGE_BASE_DIR, Settings
from app.ml.text_utils import IndonesianTextNormalizer

logger = logging.getLogger(__name__)

RAG_SYSTEM_INSTRUCTION = """Anda adalah Asisten Informasi Produk & Pengiriman UMKM Kerajinan Maltajaya di Bantul.
Jawab pertanyaan mitra atau calon pembeli HANYA berdasarkan potongan dokumen panduan resmi yang diberikan di bawah.

Aturan wajib:
1. Gunakan Bahasa Indonesia yang jelas, sopan, utuh sampai kalimat terakhir (jangan pernah memotong poin), dan mudah dibaca.
2. JANGAN gunakan karakter format Markdown seperti tanda bintang (** atau *), pagar (#), maupun backtick (`); tulis dalam teks bersih dengan baris baru untuk poin bernomor.
3. Jangan pernah menambahkan aturan di luar konteks dokumen rujukan.
"""


def strip_markdown_formatting(text: str) -> str:
    """Bersihkan simbol Markdown (**, *, `, #) agar tampil rapi di chat web dan Telegram."""
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    cleaned = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s*", "", cleaned)
    return cleaned.strip()


def chunk_markdown_documents(kb_dir: Path = KNOWLEDGE_BASE_DIR) -> List[Dict[str, str]]:
    chunks: List[Dict[str, str]] = []
    for md_file in sorted(kb_dir.glob("*.md")):
        raw_text = md_file.read_text(encoding="utf-8").strip()
        doc_title = md_file.stem
        sections = raw_text.split("\n## ")
        header_block = sections[0].strip()
        first_lines = header_block.splitlines()
        if first_lines and first_lines[0].startswith("# "):
            doc_title = first_lines[0].lstrip("# ").strip()

        for idx, sec in enumerate(sections):
            if idx == 0:
                lines = sec.splitlines()
                body = "\n".join(lines[1:]).strip()
                if not body:
                    continue
                sec_title = "Gambaran Umum"
                content = body
            else:
                lines = sec.splitlines()
                sec_title = lines[0].strip()
                content = "\n".join(lines[1:]).strip()

            if content:
                chunks.append(
                    {
                        "chunk_id": f"{md_file.stem}#{idx}",
                        "source_file": md_file.name,
                        "document_title": doc_title,
                        "section_title": sec_title,
                        "content": f"{sec_title}\n{content}",
                    }
                )
    return chunks


def build_local_embedding_pipeline(texts: List[str]) -> Tuple[Pipeline, np.ndarray]:
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    norm_step = IndonesianTextNormalizer()
    normalized_texts = norm_step.transform(texts)
    X_tfidf = tfidf.fit_transform(normalized_texts)

    max_comp = min(64, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1)
    if max_comp >= 4:
        pipe = Pipeline(
            [
                ("norm", IndonesianTextNormalizer()),
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                ("svd", TruncatedSVD(n_components=max_comp, random_state=42)),
                ("l2", Normalizer(copy=False)),
            ]
        )
    else:
        pipe = Pipeline(
            [
                ("norm", IndonesianTextNormalizer()),
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                ("l2", Normalizer(copy=False)),
            ]
        )

    dense = np.asarray(pipe.fit_transform(texts), dtype=np.float32)
    faiss.normalize_L2(dense)
    return pipe, dense


def embed_texts_with_gemini(
    texts: List[str], api_key: str, model_name: str = "gemini-embedding-001"
) -> np.ndarray:
    client = genai.Client(api_key=api_key)
    resp = client.models.embed_content(
        model=model_name,
        contents=texts,
        config=types.EmbedContentConfig(output_dimensionality=768),
    )
    vectors = [emb.values for emb in resp.embeddings]
    arr = np.asarray(vectors, dtype=np.float32)
    faiss.normalize_L2(arr)
    return arr


class InternalRAGService:
    def __init__(
        self,
        index_path: Path = ARTIFACTS_DIR / "sop_faiss.index",
        chunks_path: Path = ARTIFACTS_DIR / "rag_chunks.json",
        vectorizer_path: Path = ARTIFACTS_DIR / "rag_vectorizer.joblib",
        meta_path: Path = ARTIFACTS_DIR / "rag_metadata.json",
    ) -> None:
        self.index_path = index_path
        self.chunks_path = chunks_path
        self.vectorizer_path = vectorizer_path
        self.meta_path = meta_path
        self._index: Optional[faiss.Index] = None
        self._chunks: List[Dict[str, str]] = []
        self._local_vectorizer: Optional[Pipeline] = None
        self._embedding_mode: str = "local_svd"

    def load(self) -> bool:
        if not (self.index_path.exists() and self.chunks_path.exists()):
            return False
        self._index = faiss.read_index(str(self.index_path))
        self._chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        if self.vectorizer_path.exists():
            self._local_vectorizer = joblib.load(self.vectorizer_path)
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self._embedding_mode = str(meta.get("embedding_mode", "local_svd"))
        return True

    @property
    def is_loaded(self) -> bool:
        return self._index is not None and len(self._chunks) > 0

    def _encode_query(self, query: str, settings: Settings) -> np.ndarray:
        if self._embedding_mode == "gemini_embedding" and settings.gemini_api_key.strip():
            try:
                return embed_texts_with_gemini(
                    [query],
                    api_key=settings.gemini_api_key.strip(),
                    model_name=settings.gemini_embedding_model,
                )
            except Exception as exc:
                logger.warning("Gemini query embedding failed; checking local fallback: %s", exc)

        if self._local_vectorizer is None:
            raise RuntimeError("Vektorisasi lokal RAG belum dimuat.")
        vec = np.asarray(self._local_vectorizer.transform([query]), dtype=np.float32)
        faiss.normalize_L2(vec)
        return vec

    def retrieve(
        self, query: str, settings: Settings, top_k: int = 3
    ) -> List[Dict[str, Any]]:
        if not self.is_loaded and not self.load():
            raise RuntimeError("Indeks FAISS SOP internal belum dibangun.")
        assert self._index is not None

        q_vec = self._encode_query(query, settings)
        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(q_vec, k)

        hits: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[int(idx)]
            hits.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "source_file": chunk["source_file"],
                    "section_title": chunk["section_title"],
                    "score": round(float(score), 4),
                    "content": chunk["content"],
                }
            )
        return hits

    @staticmethod
    def _extractive_fallback_answer(hits: List[Dict[str, Any]]) -> str:
        if not hits:
            return "Belum ditemukan informasi panduan yang sesuai untuk pertanyaan tersebut."
        best = hits[0]
        raw_lines = [
            strip_markdown_formatting(ln).strip()
            for ln in best["content"].splitlines()
            if ln.strip()
        ]
        if not raw_lines:
            return strip_markdown_formatting(best["content"])

        sec_title = strip_markdown_formatting(best.get("section_title", "")).strip()
        # Jika baris pertama di content sama persis dengan section_title, hindari pengulangan judul
        body_lines = (
            raw_lines[1:]
            if len(raw_lines) > 1 and raw_lines[0].lower() == sec_title.lower()
            else raw_lines
        )
        formatted_lines: List[str] = []
        for ln in body_lines:
            if ln.startswith("- "):
                formatted_lines.append(f"  • {ln[2:].strip()}")
            else:
                formatted_lines.append(ln)
        return "\n".join(formatted_lines)

    def answer_question(
        self, query: str, settings: Settings, top_k: int = 3
    ) -> Dict[str, Any]:
        hits = self.retrieve(query, settings=settings, top_k=top_k)
        context_block = "\n\n---\n\n".join(
            f"[{h['source_file']} - {h['section_title']}]\n{h['content']}" for h in hits
        )

        api_key = settings.gemini_api_key.strip()
        if api_key and hits:
            prompt = (
                f"Dokumen Rujukan Resmi Maltajaya:\n{context_block}\n\n"
                f"Pertanyaan: {query}\nJawaban:"
            )
            try:
                timeout_ms = int(settings.gemini_timeout_seconds * 1000)
                client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(timeout=timeout_ms),
                )
                resp = client.models.generate_content(
                    model=settings.gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=RAG_SYSTEM_INSTRUCTION,
                        temperature=0.15,
                        max_output_tokens=900,
                    ),
                )
                answer_text = strip_markdown_formatting(resp.text or "")
                if answer_text:
                    return {
                        "answer": answer_text,
                        "provider": "gemini_rag",
                        "is_fallback": False,
                        "sources": [
                            {
                                "chunk_id": h["chunk_id"],
                                "section_title": h["section_title"],
                                "score": h["score"],
                            }
                            for h in hits
                        ],
                    }
            except Exception as exc:
                logger.warning("Gemini RAG generation fallback triggered: %s", exc)

        return {
            "answer": self._extractive_fallback_answer(hits),
            "provider": "faiss_extractive_fallback",
            "is_fallback": True,
            "sources": [
                {
                    "chunk_id": h["chunk_id"],
                    "section_title": h["section_title"],
                    "score": h["score"],
                }
                for h in hits
            ],
        }
