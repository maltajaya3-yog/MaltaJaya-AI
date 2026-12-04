import logging
from typing import List

from google import genai
from google.genai import types

from app.config import Settings
from app.rag.guardrail import POLITE_REFUSAL_MESSAGE, check_operational_context
from app.rag.models import (
    AssistantQueryResult,
    MatchedProductItem,
    RagSourceItem,
)
from app.rag.nlp_models import PartnerNLPService
from app.rag.rag_engine import InternalRAGService
from app.rag.stock_connector import (
    LiveStockBandingService,
    build_whatsapp_handoff_url,
)

logger = logging.getLogger(__name__)

STOCK_CONCIERGE_SYSTEM_PROMPT = """Anda adalah Asisten Layanan Katalog & Kemitraan B2B UMKM Kerajinan Maltajaya di Bantul.
Jawab pertanyaan calon pembeli atau mitra toko berdasarkan DATA KETERSEDIAAN PRODUK dan DOKUMEN RUJUKAN yang diberikan.

Aturan wajib:
1. Gunakan Bahasa Indonesia yang sopan, ramah, ringkas, dan rapi (maksimal 90 kata).
2. Tampilkan daftar produk secara bersih hanya berupa Nama Produk (Bahan, Ukuran) tanpa kode SKU internal seperti [P-001] dan tanpa menebak harga rupiah maupun angka jumlah stok gudang.
3. JANGAN menulis URL mentah di dalam teks jawaban karena tombol WhatsApp sudah ditampilkan terpisah di bawah pesan.
"""


class PartnerAssistantOrchestrator:
    """Orkestrator triase mitra B2B: Guardrail, 4-Intent Router, Live Stock Banding, FAISS RAG, & WA Handoff."""

    def __init__(
        self,
        nlp_service: PartnerNLPService,
        rag_service: InternalRAGService,
        stock_service: LiveStockBandingService,
    ) -> None:
        self.nlp_service = nlp_service
        self.rag_service = rag_service
        self.stock_service = stock_service

    def _format_stock_response(
        self,
        query: str,
        matched: List[dict],
        exact_match_found: bool,
        rag_hits: List[dict],
        settings: Settings,
    ) -> tuple[str, str, bool]:
        if not matched and not exact_match_found:
            no_match_text = (
                "Saat ini varian spesifik tersebut belum tercantum pada stok siap kirim kami, "
                "namun dapat dipesan melalui skema Pre-Order / cetak produksi khusus.\n\n"
                f"Silakan tekan tombol WhatsApp di bawah untuk konsultasi ukuran dan estimasi pengerjaan bersama {settings.company_whatsapp_label}."
            )
            return no_match_text, "live_stock_deterministic", False

        lines = []
        for m in matched:
            label = m.get("display_label") or f"{m['name']} ({m['variant_label']}, {m['size_label']})"
            if m.get("availability_band") == "pre_order":
                lines.append(f"• {label} — Pre-Order")
            elif m.get("availability_band") == "limited_stock":
                lines.append(f"• {label} — Stok Terbatas")
            else:
                lines.append(f"• {label}")
        stock_block = "\n".join(lines)

        api_key = settings.gemini_api_key.strip()
        if api_key and matched:
            rag_snippet = "\n".join(h["content"] for h in rag_hits[:2])
            prompt = (
                f"Daftar Produk Tersedia:\n{stock_block}\n\n"
                f"Info Pendukung:\n{rag_snippet}\n\n"
                f"Pertanyaan Pembeli: {query}\nJawaban:"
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
                        system_instruction=STOCK_CONCIERGE_SYSTEM_PROMPT,
                        temperature=0.2,
                        max_output_tokens=280,
                    ),
                )
                gen_text = (resp.text or "").strip()
                if gen_text:
                    return gen_text, "gemini_stock_rag", False
            except Exception as exc:
                logger.warning("Gemini stock synthesis fallback triggered: %s", exc)

        det_text = (
            "Berikut koleksi yang tersedia saat ini:\n"
            f"{stock_block}\n\n"
            f"Untuk informasi harga, ongkos kirim, dan pemesanan nota, silakan hubungi {settings.company_whatsapp_label} melalui tombol di bawah."
        )
        return det_text, "live_stock_deterministic", False

    def handle_query(self, query: str, settings: Settings) -> AssistantQueryResult:
        clean_q = query.strip()

        in_context, _ = check_operational_context(clean_q)
        if not in_context:
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=True,
                detected_intent="out_of_context",
                intent_confidence=1.0,
                routed_to="guardrail_refusal",
                answer=POLITE_REFUSAL_MESSAGE,
                provider="context_guardrail",
                is_fallback=False,
            )

        intent, confidence, _ = self.nlp_service.predict_intent(clean_q)

        # 1. Keluhan / Masukan -> Model Klasifikasi Sentimen (2 Kelas) + Eskalasi ke Owner
        if intent == "keluhan_komplain":
            fb_eval = self.nlp_service.classify_feedback(clean_q)
            wa_complaint_msg = (
                f"Halo {settings.company_whatsapp_label}, saya ingin menyampaikan tindak lanjut "
                f"terkait pesanan Maltajaya: {clean_q[:180]}"
            )
            wa_url = build_whatsapp_handoff_url(settings.company_whatsapp_number, wa_complaint_msg)

            if fb_eval["needs_owner_escalation"]:
                answer_text = (
                    "Mohon maaf atas ketidaknyamanan yang Anda alami. Laporan ini telah kami tandai "
                    "sebagai prioritas dan diteruskan langsung kepada Pemilik Usaha / Manajer Operasional "
                    "(Pak Mahmudi).\n\n"
                    "Mohon siapkan nomor nota beserta foto kondisi barang, lalu tekan tombol WhatsApp di bawah untuk penanganan segera."
                )
            else:
                answer_text = (
                    "Terima kasih atas masukan dan konfirmasi Anda kepada UMKM Kerajinan Maltajaya. "
                    "Apabila membutuhkan bantuan lanjutan, silakan tekan tombol WhatsApp di bawah."
                )

            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent=intent,
                intent_confidence=confidence,
                routed_to="owner_complaint_escalation",
                answer=answer_text,
                provider=str(fb_eval["model_name"]),
                is_fallback=False,
                whatsapp_handoff_url=wa_url,
                escalation_analysis=fb_eval,
            )

        # 2. Cek Ketersediaan Produk & Stok -> Live Stock Banding + FAISS RAG
        if intent == "tanya_produk_stok":
            stock_info = self.stock_service.search_availability(clean_q, settings=settings, max_results=5)
            rag_hits = self.rag_service.retrieve(clean_q, settings=settings, top_k=2)
            ans_text, prov, is_fb = self._format_stock_response(
                query=clean_q,
                matched=stock_info["matched_items"],
                exact_match_found=bool(stock_info.get("exact_match_found", True)),
                rag_hits=rag_hits,
                settings=settings,
            )
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent=intent,
                intent_confidence=confidence,
                routed_to="live_stock_and_rag",
                answer=ans_text,
                provider=prov,
                is_fallback=is_fb,
                whatsapp_handoff_url=stock_info["whatsapp_handoff_url"],
                matched_products=[MatchedProductItem(**m) for m in stock_info["matched_items"]],
                sources=[
                    RagSourceItem(
                        chunk_id=h["chunk_id"],
                        section_title=h["section_title"],
                        score=h["score"],
                    )
                    for h in rag_hits
                ],
            )

        # 3. Niat Pemesanan / Harga Grosir / Nota -> Kualifikasi Stok + Handoff Konversi WhatsApp
        if intent == "pemesanan_nota":
            stock_info = self.stock_service.search_availability(clean_q, settings=settings, max_results=3)
            wa_url = stock_info["whatsapp_handoff_url"]
            matched = stock_info["matched_items"]
            item_summary = ""
            if matched:
                top_m = matched[0]
                label = top_m.get("display_label") or f"{top_m['name']} ({top_m['size_label']})"
                item_summary = f"Produk rujukan: {label} ({top_m['availability_text']}).\n\n"

            answer_text = (
                f"{item_summary}"
                "Untuk konfirmasi harga mitra/grosir, perhitungan ongkos kirim ekspedisi peti kayu, "
                "serta penerbitan Nota A4 resmi, silakan lanjutkan melalui tombol WhatsApp di bawah."
            )
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent=intent,
                intent_confidence=confidence,
                routed_to="whatsapp_order_handoff",
                answer=answer_text,
                provider=stock_info["source_mode"],
                is_fallback=False,
                whatsapp_handoff_url=wa_url,
                matched_products=[MatchedProductItem(**m) for m in matched],
            )

        # 4. Pertanyaan Pengiriman, Packing Peti Kayu, Estimasi PO, & Prosedur Umum -> FAISS RAG
        rag_res = self.rag_service.answer_question(clean_q, settings=settings, top_k=3)
        wa_general = build_whatsapp_handoff_url(
            settings.company_whatsapp_number,
            f"Halo {settings.company_whatsapp_label}, saya ingin berkonsultasi mengenai produk dan pengiriman Maltajaya.",
        )
        return AssistantQueryResult(
            query=clean_q,
            refused_out_of_context=False,
            detected_intent=intent,
            intent_confidence=confidence,
            routed_to="rag_knowledge_base",
            answer=str(rag_res["answer"]),
            provider=str(rag_res["provider"]),
            is_fallback=bool(rag_res["is_fallback"]),
            whatsapp_handoff_url=wa_general,
            sources=[RagSourceItem(**s) for s in rag_res["sources"]],
        )
