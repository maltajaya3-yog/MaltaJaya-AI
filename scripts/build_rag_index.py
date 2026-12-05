import argparse
import json
from pathlib import Path
import sys

import faiss
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import ARTIFACTS_DIR, KNOWLEDGE_BASE_DIR, get_settings
from app.rag.rag_engine import (
    build_local_embedding_pipeline,
    chunk_markdown_documents,
    embed_texts_with_gemini,
)


def build_and_save_index(provider: str = "auto") -> dict:
    settings = get_settings()
    chunks = chunk_markdown_documents(KNOWLEDGE_BASE_DIR)
    if not chunks:
        raise RuntimeError(f"Tidak ditemukan dokumen SOP pada {KNOWLEDGE_BASE_DIR}")

    texts = [
        f"{c['document_title']} {c['section_title']}\n{c['content']}"
        for c in chunks
    ]
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Selalu bangun dan simpan local SVD vectorizer sebagai cadangan maupun default ringan
    local_pipe, local_vectors = build_local_embedding_pipeline(texts)
    joblib.dump(local_pipe, ARTIFACTS_DIR / "rag_vectorizer.joblib")

    use_gemini = provider == "gemini" or (
        provider == "auto" and bool(settings.gemini_api_key.strip())
    )

    if use_gemini:
        vectors = embed_texts_with_gemini(
            texts,
            api_key=settings.gemini_api_key.strip(),
            model_name=settings.gemini_embedding_model,
        )
        embedding_mode = "gemini_embedding"
    else:
        vectors = local_vectors
        embedding_mode = "local_svd"

    dim = int(vectors.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, str(ARTIFACTS_DIR / "sop_faiss.index"))
    (ARTIFACTS_DIR / "rag_chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    meta = {
        "embedding_mode": embedding_mode,
        "vector_dimension": dim,
        "total_chunks": len(chunks),
        "index_type": "IndexFlatIP",
    }
    (ARTIFACTS_DIR / "rag_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bangun indeks vektor FAISS dari dokumen SOP internal Maltajaya."
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "local", "gemini"],
        default="local",
        help="Mode embedding: local (deterministik bebas kuota) atau gemini.",
    )
    args = parser.parse_args()
    meta = build_and_save_index(provider=args.provider)
    print(
        f"FAISS RAG index built: {meta['total_chunks']} chunks | "
        f"dim={meta['vector_dimension']} | mode={meta['embedding_mode']}"
    )


if __name__ == "__main__":
    main()
