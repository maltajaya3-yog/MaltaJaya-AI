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
from app.rag.rag_engine import InternalRAGService, strip_markdown_formatting
from app.rag.stock_connector import (
    LiveStockBandingService,
    build_whatsapp_handoff_url,
)

logger = logging.getLogger(__name__)

STOCK_CONCIERGE_SYSTEM_PROMPT = """Anda adalah pelayan katalog Kerajinan Maltajaya.
Jawab pertanyaan pelanggan atau toko langganan berdasarkan DATA KETERSEDIAAN PRODUK dan DOKUMEN RUJUKAN yang diberikan.

Aturan wajib:
1. Gunakan Bahasa Indonesia sehari-hari yang sopan, hangat, sederhana, dan ringkas (hindari istilah teknis seperti B2B, real-time, atau Nota A4; cukup sebut nota pesanan).
2. Tampilkan daftar produk secara bersih hanya berupa Nama Produk (Bahan, Ukuran) tanpa kode SKU internal seperti [P-001] dan tanpa menebak harga maupun jumlah stok gudang.
3. JANGAN menulis URL mentah atau simbol Markdown (** atau *) di dalam teks jawaban.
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
        stock_info: dict,
        rag_hits: List[dict],
        settings: Settings,
    ) -> tuple[str, str, bool]:
        q_mode = stock_info.get("query_mode", "specific_search")
        matched: List[dict] = stock_info.get("matched_items", [])
        exact_match_found = bool(stock_info.get("exact_match_found", True))

        if q_mode == "broad_overview":
            overview_lines: List[str] = stock_info.get("overview_lines", [])
            target_cat = stock_info.get("target_category", "patung dan salib")
            overview_block = "\n".join(overview_lines)
            if target_cat == "patung":
                scale_note = (
                    "Selain stok siap kirim di atas, Maltajaya memproduksi lebih dari 1.700 variasi patung "
                    "(ukuran 4 cm hingga 300 cm, pilihan warna klasik, putih, ivory, mutiara, hingga batik tulis) "
                    "yang dapat dipesan cetak."
                )
            elif target_cat == "salib":
                scale_note = (
                    "Selain stok siap kirim di atas, tersedia lebih dari 1.100 variasi salib dinding dan salib meja "
                    "(ukuran 15 cm hingga 250 cm berbahan kayu jati, sono, dan kayu hitam)."
                )
            else:
                scale_note = (
                    "Selain stok siap kirim di atas, katalog Maltajaya mencakup lebih dari 2.800 variasi ukuran "
                    "dan warna patung maupun salib yang dapat dipesan cetak."
                )

            overview_text = (
                f"Koleksi {target_cat} siap kirim di gudang Maltajaya saat ini dikelompokkan dalam lini berikut:\n"
                f"{overview_block}\n\n"
                f"{scale_note}\n\n"
                f"Ketik nama tokoh atau seri beserta ukuran yang Anda cari untuk cek detailnya, atau tekan tombol WhatsApp di bawah untuk pemesanan."
            )
            return overview_text, "live_stock_overview", False

        if not matched and not exact_match_found:
            no_match_text = (
                "Saat ini barang tersebut sedang belum tersedia di stok siap kirim, "
                "tetapi tetap bisa kami buatkan melalui pesanan cetak di bengkel produksi.\n\n"
                f"Silakan tekan tombol WhatsApp di bawah untuk menanyakan ukuran dan lama pengerjaan bersama {settings.company_whatsapp_label}."
            )
            return no_match_text, "live_stock_deterministic", False

        grouped_lines: List[str] = stock_info.get("grouped_model_lines") or []
        if not grouped_lines:
            for m in matched:
                label = m.get("display_label") or f"{m['name']} ({m['variant_label']}, {m['size_label']})"
                grouped_lines.append(f"• {label}")
        stock_block = "\n".join(grouped_lines)

        req_qty = stock_info.get("requested_qty")
        if req_qty and len(matched) == 1:
            m0 = matched[0]
            single_text = (
                f"Status ketersediaan produk:\n"
                f"• {m0['display_label']} — {m0['availability_text']}\n\n"
                f"Untuk informasi harga, ongkos kirim, dan pembuatan nota pesanan, silakan hubungi {settings.company_whatsapp_label} melalui tombol di bawah."
            )
            return single_text, "live_stock_deterministic", False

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
                        max_output_tokens=360,
                    ),
                )
                gen_text = strip_markdown_formatting(resp.text or "")
                if gen_text:
                    return gen_text, "gemini_stock_rag", False
            except Exception as exc:
                logger.warning("Gemini stock synthesis fallback triggered: %s", exc)

        det_text = (
            "Berikut koleksi yang sesuai di katalog Maltajaya:\n"
            f"{stock_block}\n\n"
            f"Tersedia pula pilihan ukuran dan warna lainnya melalui pesanan cetak. Silakan tekan tombol WhatsApp di bawah untuk informasi harga dan pemesanan bersama {settings.company_whatsapp_label}."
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
            stock_info = self.stock_service.search_availability(clean_q, settings=settings, max_results=12)
            rag_hits = self.rag_service.retrieve(clean_q, settings=settings, top_k=2)
            ans_text, prov, is_fb = self._format_stock_response(
                query=clean_q,
                stock_info=stock_info,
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

        # 3. Niat Pemesanan / Harga / Nota -> Panduan Singkat + Tombol WhatsApp Admin
        if intent == "pemesanan_nota":
            stock_info = self.stock_service.search_availability(clean_q, settings=settings, max_results=3)
            wa_url = stock_info["whatsapp_handoff_url"]
            matched = stock_info["matched_items"]
            exact_found = bool(stock_info.get("exact_match_found", False))

            # Jika penanya menanyakan cara/prosedur memesan secara umum tanpa menyebut produk spesifik
            is_how_to_order = any(w in clean_q.lower() for w in ("bagaimana", "gimana", "cara", "prosedur", "langkah"))
            if is_how_to_order:
                answer_text = (
                    "Cara pemesanan produk di Maltajaya:\n"
                    "1. Sampaikan nama patung atau salib beserta ukuran dan jumlah yang dibutuhkan.\n"
                    "2. Admin akan menginformasikan rincian harga, ongkos kirim, serta pilihan pembayaran (tunai atau tempo bagi toko langganan).\n"
                    "3. Setelah disepakati, pesanan langsung dibuatkan nota resmi untuk segera dikemas dan dikirim.\n\n"
                    f"Silakan tekan tombol WhatsApp di bawah untuk langsung terhubung dengan {settings.company_whatsapp_label}."
                )
            else:
                item_summary = ""
                if matched and exact_found:
                    top_m = matched[0]
                    label = top_m.get("display_label") or f"{top_m['name']} ({top_m['size_label']})"
                    item_summary = f"Produk yang ditanyakan: {label} ({top_m['availability_text']}).\n\n"

                answer_text = (
                    f"{item_summary}"
                    "Untuk informasi harga, perhitungan ongkos kirim ekspedisi, "
                    f"serta pembuatan nota pesanan, silakan lanjutkan melalui tombol WhatsApp {settings.company_whatsapp_label} di bawah."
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
        #    Jawaban ditampilkan utuh tanpa memotong kalimat dan tanpa memunculkan tombol WA konversi
        #    kecuali pengguna memang menanyakan cara pemesanan/nota.
        rag_res = self.rag_service.answer_question(clean_q, settings=settings, top_k=3)
        return AssistantQueryResult(
            query=clean_q,
            refused_out_of_context=False,
            detected_intent=intent,
            intent_confidence=confidence,
            routed_to="rag_knowledge_base",
            answer=str(rag_res["answer"]),
            provider=str(rag_res["provider"]),
            is_fallback=bool(rag_res["is_fallback"]),
            whatsapp_handoff_url=None,
            sources=[RagSourceItem(**s) for s in rag_res["sources"]],
        )
