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
Jawab pertanyaan calon pembeli atau mitra toko berdasarkan DATA KETERSEDIAAN STOK dan DOKUMEN RUJUKAN yang diberikan.

Aturan wajib:
1. Gunakan Bahasa Indonesia yang sopan, ramah, ringkas, dan jelas (maksimal 120 kata).
2. JANGAN PERNAH menyebutkan angka jumlah stok mentah gudang atau menebak harga rupiah produk. Gunakan hanya status ketersediaan yang tertera (Ready Stock / Stok Terbatas / Pre-Order).
3. Ajak penanya melanjutkan konfirmasi harga rekanan, ongkos kirim, dan penerbitan Nota A4 melalui tautan WhatsApp Admin resmi yang disertakan.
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
        wa_url: str,
        rag_hits: List[dict],
        settings: Settings,
    ) -> tuple[str, str, bool]:
        lines = [
            f"- [{m['sku_code']}] {m['name']} ({m['variant_label']}, {m['size_label']}): {m['availability_text']}"
            for m in matched
        ]
        stock_block = "\n".join(lines)

        api_key = settings.gemini_api_key.strip()
        if api_key and matched:
            rag_snippet = "\n".join(h["content"] for h in rag_hits[:2])
            prompt = (
                f"Data Ketersediaan Produk Sistem Maltajaya:\n{stock_block}\n\n"
                f"Info Pendukung Katalog/Pengiriman:\n{rag_snippet}\n\n"
                f"Pertanyaan Mitra/Pembeli: {query}\nJawaban:"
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
                        max_output_tokens=360,
                    ),
                )
                gen_text = (resp.text or "").strip()
                if gen_text:
                    return f"{gen_text}\n\nLanjut Pemesanan (WhatsApp Admin): {wa_url}", "gemini_stock_rag", False
            except Exception as exc:
                logger.warning("Gemini stock synthesis fallback triggered: %s", exc)

        det_text = (
            "Berikut status ketersediaan produk di UMKM Kerajinan Maltajaya:\n"
            f"{stock_block}\n\n"
            "Untuk konfirmasi harga mitra/grosir, ongkos kirim ekspedisi peti kayu, dan penerbitan Nota A4, "
            f"silakan hubungi {settings.company_whatsapp_label} melalui tautan berikut:\n{wa_url}"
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
                    "Mohon maaf atas ketidaknyamanan yang Anda alami. Laporan keluhan ini telah kami tandai "
                    "sebagai prioritas dan diteruskan langsung kepada Pemilik Usaha / Manajer Operasional "
                    "(Pak Mahmudi) untuk penanganan segera.\n\n"
                    "Mohon siapkan nomor nota A4 beserta dokumentasi foto/video kondisi barang saat peti dibuka, "
                    f"lalu klik tautan WhatsApp Prioritas berikut agar tim kami dapat langsung memproses solusi:\n{wa_url}"
                )
            else:
                answer_text = (
                    "Terima kasih atas masukan dan konfirmasi Anda kepada UMKM Kerajinan Maltajaya. "
                    f"Apabila membutuhkan bantuan lanjutan dari admin, silakan hubungi:\n{wa_url}"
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
            stock_info = self.stock_service.search_availability(clean_q, settings=settings, max_results=4)
            rag_hits = self.rag_service.retrieve(clean_q, settings=settings, top_k=2)
            ans_text, prov, is_fb = self._format_stock_response(
                query=clean_q,
                matched=stock_info["matched_items"],
                wa_url=stock_info["whatsapp_handoff_url"],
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
                item_summary = (
                    f"Status produk rujukan [{top_m['sku_code']}] {top_m['name']} "
                    f"({top_m['size_label']}): {top_m['availability_text']}.\n\n"
                )

            answer_text = (
                f"{item_summary}"
                "Untuk konfirmasi harga grosir/rekanan, perhitungan ongkos kirim kargo peti kayu, "
                "kesepakatan pembayaran (Tunai atau Nota Tempo khusus toko mitra terdaftar), serta "
                f"penerbitan Nota A4 resmi, silakan lanjutkan pemesanan langsung ke {settings.company_whatsapp_label}:\n"
                f"{wa_url}"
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
