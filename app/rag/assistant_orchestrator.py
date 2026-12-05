import logging
import re
from typing import List

from google import genai
from google.genai import types

from app.config import Settings
from app.ml.text_utils import normalize_indonesian_text
from app.rag.guardrail import (
    POLITE_REFUSAL_MESSAGE,
    check_operational_context,
    is_pure_greeting_or_thanks,
)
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
3. Sampaikan juga bahwa selain produk katalog, Maltajaya melayani pesanan custom (ukuran, warna/motif lukis batik tulis, maupun desain khusus).
4. JANGAN menulis URL mentah atau simbol Markdown (** atau *) di dalam teks jawaban.
"""

COMPLAINT_CUE_RE = re.compile(
    r"\b(?:komplain|keluhan|rusak|retak|patah|pecah|cacat|lecet|mengelupas|salah\s+kirim|"
    r"kurang\s+barang|klaim|retur|kecewa)\b"
)
CUSTOM_CUE_RE = re.compile(
    r"\b(?:custom|request|desain\s+sendiri|model\s+sendiri|bentuk\s+khusus|ukuran\s+khusus|"
    r"warna\s+khusus|bikin\s+khusus|sesuai\s+foto|sesuai\s+gambar|ukir\s+khusus)\b"
)
LOCATION_HOURS_CUE_RE = re.compile(
    r"\b(?:alamat|lokasi|jam\s+buka|jam\s+kerja|jam\s+operasional|buka\s+jam|tutup\s+jam|"
    r"hari\s+minggu\s+buka|buka\s+hari|ambil\s+sendiri|ambil\s+langsung|jemput\s+langsung|"
    r"datang\s+langsung|dimana\s+(?:gudang|bengkel|toko|workshop|maltajaya))\b"
)
SHIPPING_CARE_CUE_RE = re.compile(
    r"\b(?:packing|kemas|pengemasan|peti\s+kayu|bubble|pengiriman|kirim\s+ke|luar\s+pulau|"
    r"ekspedisi|kargo|berapa\s+lama|lama\s+pengerjaan|estimasi\s+pengerjaan|"
    r"merawat|perawatan|membersihkan)\b"
)
ORDER_PRICE_CUE_RE = re.compile(
    r"\b(?:berapa\s+harga|harga\s+berapa|daftar\s+harga|pricelist|info\s+harga|ongkir|biaya\s+kirim|"
    r"cara\s+pesan|cara\s+memesan|cara\s+order|cara\s+beli|prosedur\s+pemesanan|langkah\s+pemesanan|"
    r"minimal\s+order|diskon|grosir|reseller|bayar\s+tempo|jatuh\s+tempo|pembayaran|transfer|rekening|"
    r"mau\s+pesan|ingin\s+pesan|ingin\s+memesan|mau\s+beli|mau\s+order)\b"
)
STOCK_CATALOG_CUE_RE = re.compile(
    r"\b(?:ada|jual|sedia|punya|cari|koleksi|katalog|ready|tersedia|stok|stock|ukuran\s+berapa|"
    r"patung|salib|lilin|perjamuan|natal|pieta|rosario|alkitab|buku|hosti|kasula)\b"
)


class PartnerAssistantOrchestrator:
    """Orkestrator percakapan katalog Maltajaya: Guardrail, Intent Disambiguation, Stock RAG, & WA Handoff."""

    def __init__(
        self,
        nlp_service: PartnerNLPService,
        rag_service: InternalRAGService,
        stock_service: LiveStockBandingService,
    ) -> None:
        self.nlp_service = nlp_service
        self.rag_service = rag_service
        self.stock_service = stock_service

    def _resolve_effective_intent(self, norm_q: str, ml_intent: str) -> str:
        """Padukan prediksi ML 4-intent dengan aturan linguistik presisi tinggi agar bebas salah arah."""
        if COMPLAINT_CUE_RE.search(norm_q):
            return "keluhan_komplain"
        if CUSTOM_CUE_RE.search(norm_q):
            return "custom_order"
        if LOCATION_HOURS_CUE_RE.search(norm_q):
            return "location_hours"
        if SHIPPING_CARE_CUE_RE.search(norm_q):
            return "info_pengiriman_prosedur"
        if ORDER_PRICE_CUE_RE.search(norm_q):
            return "pemesanan_nota"
        if STOCK_CATALOG_CUE_RE.search(norm_q):
            return "tanya_produk_stok"
        # Jangan pernah memicu eskalasi keluhan jika sama sekali tidak ada indikasi kendala/komplain
        if ml_intent == "keluhan_komplain":
            return "tanya_produk_stok"
        return ml_intent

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

        if q_mode == "non_sculpture_item":
            msg = (
                "Saat ini Maltajaya berfokus memproduksi kerajinan patung fiberglass, relief, tempat lilin doa, "
                "serta salib kayu (belum menyediakan perlengkapan seperti buku doa, kalung rosario, atau busana liturgi).\n\n"
                "Silakan ketik nama patung atau salib apabila ada koleksi kerajinan yang ingin Anda cari."
            )
            return msg, "live_stock_deterministic", False

        if q_mode == "broad_overview":
            overview_lines: List[str] = stock_info.get("overview_lines", [])
            target_cat = stock_info.get("target_category", "patung dan salib")
            overview_block = "\n".join(overview_lines)
            if target_cat == "patung":
                scale_note = (
                    "Selain stok siap kirim di atas, Maltajaya memproduksi lebih dari 1.700 variasi ukuran "
                    "(4 cm hingga 300 cm) dan pilihan warna (klasik, putih, ivory, mutiara, hingga lukis batik tulis), "
                    "serta melayani pesanan custom (ukuran khusus, warna, maupun bentuk sesuai foto permintaan)."
                )
            elif target_cat == "salib":
                scale_note = (
                    "Selain stok siap kirim di atas, tersedia lebih dari 1.100 variasi salib dinding dan salib meja "
                    "(15 cm hingga 250 cm berbahan kayu jati, sono, dan kayu hitam), serta melayani pesanan custom "
                    "ukuran maupun model khusus untuk gereja dan kapel."
                )
            else:
                scale_note = (
                    "Selain stok siap kirim di atas, Maltajaya memiliki lebih dari 2.800 variasi patung dan salib "
                    "serta melayani pesanan custom (ukuran, warna/motif batik tulis, maupun desain khusus sesuai permintaan)."
                )

            overview_text = (
                f"Koleksi {target_cat} siap kirim di gudang Maltajaya saat ini meliputi lini berikut:\n"
                f"{overview_block}\n\n"
                f"{scale_note}\n\n"
                f"Ketik nama tokoh atau seri beserta ukuran yang Anda cari untuk cek detailnya, atau tekan tombol WhatsApp di bawah untuk pemesanan."
            )
            return overview_text, "live_stock_overview", False

        if not matched and not exact_match_found:
            no_match_text = (
                "Saat ini varian tersebut sedang belum ada pada daftar stok siap kirim di gudang, "
                "tetapi tetap bisa kami buatkan melalui pesanan cetak maupun pesanan custom (ukuran, warna, dan bentuk sesuai permintaan).\n\n"
                f"Silakan tekan tombol WhatsApp di bawah untuk berkonsultasi mengenai ukuran dan waktu pengerjaan bersama {settings.company_whatsapp_label}."
            )
            return no_match_text, "live_stock_deterministic", False

        grouped_lines: List[str] = stock_info.get("grouped_model_lines") or []
        if not grouped_lines:
            for m in matched:
                label = m.get("display_label") or f"{m['name']} ({m['variant_label']}, {m['size_label']})"
                grouped_lines.append(f"• {label}")
        stock_block = "\n".join(grouped_lines)

        size_hint = stock_info.get("requested_size_hint")
        exact_size_hit = bool(stock_info.get("exact_size_hit", False))
        req_qty = stock_info.get("requested_qty")

        if size_hint and not exact_size_hit and matched:
            alt_text = (
                f"Untuk ukuran {size_hint} saat ini sedang tidak tersedia di stok siap kirim, "
                f"namun dapat kami buatkan melalui pesanan cetak atau custom.\n\n"
                f"Sebagai perbandingan, berikut ukuran yang saat ini tersedia di gudang:\n"
                f"{stock_block}\n\n"
                f"Silakan tekan tombol WhatsApp di bawah untuk memesan ukuran {size_hint} maupun ukuran yang tersedia."
            )
            return alt_text, "live_stock_deterministic", False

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
                f"Pertanyaan Pelanggan: {query}\nJawaban:"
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
                        max_output_tokens=400,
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
            f"Tersedia pula ukuran lain serta layanan pesanan custom (ukuran, warna/motif batik tulis, maupun desain khusus). "
            f"Silakan tekan tombol WhatsApp di bawah untuk informasi harga dan pemesanan bersama {settings.company_whatsapp_label}."
        )
        return det_text, "live_stock_deterministic", False

    def handle_query(self, query: str, settings: Settings) -> AssistantQueryResult:
        clean_q = query.strip()

        is_greet, greet_kind = is_pure_greeting_or_thanks(clean_q)
        if is_greet:
            greet_reply = (
                "Sama-sama, terima kasih kembali telah menghubungi Kerajinan Maltajaya. "
                "Silakan ketik kapan saja apabila ada patung atau salib lain yang ingin ditanyakan."
                if greet_kind == "thanks"
                else "Halo, selamat datang di Layanan Katalog Kerajinan Maltajaya. "
                "Silakan ketik nama patung atau salib yang ingin Anda cari, menanyakan pesanan custom, pengemasan, maupun cara pemesanan."
            )
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent="sapaan_pelanggan",
                intent_confidence=1.0,
                routed_to="rag_knowledge_base",
                answer=greet_reply,
                provider="greeting_handler",
                is_fallback=False,
                whatsapp_handoff_url=None,
            )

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

        norm_q = normalize_indonesian_text(clean_q)
        ml_intent, confidence, _ = self.nlp_service.predict_intent(clean_q)
        intent = self._resolve_effective_intent(norm_q, ml_intent)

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
                    "Terima kasih atas masukan dan konfirmasi Anda kepada Kerajinan Maltajaya. "
                    "Apabila membutuhkan bantuan lanjutan, silakan tekan tombol WhatsApp di bawah."
                )

            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent="keluhan_komplain",
                intent_confidence=confidence,
                routed_to="owner_complaint_escalation",
                answer=answer_text,
                provider=str(fb_eval["model_name"]),
                is_fallback=False,
                whatsapp_handoff_url=wa_url,
                escalation_analysis=fb_eval,
            )

        # 2. Pesanan Custom (Ukuran, Warna/Batik Tulis, maupun Model Khusus)
        if intent == "custom_order":
            wa_custom = build_whatsapp_handoff_url(
                settings.company_whatsapp_number,
                f"Halo {settings.company_whatsapp_label}, saya ingin berkonsultasi mengenai pesanan custom di Maltajaya ({clean_q[:120]}).",
            )
            custom_text = (
                "Ya, Kerajinan Maltajaya melayani pesanan custom (khusus) untuk kebutuhan pribadi, toko rohani, gereja, kapel, maupun gua Maria:\n"
                "1. Custom Ukuran: Mulai ukuran meja kecil hingga patung gereja/taman doa berukuran besar (hingga 3 meter).\n"
                "2. Custom Warna & Lukis Motif: Pilihan warna klasik, putih, ivory, mutiara, emas/tembaga, hingga lukis Batik Tulis sesuai permintaan.\n"
                "3. Custom Model / Bentuk: Pembuatan patung atau salib kayu berdasarkan contoh foto maupun spesifikasi khusus pemesan.\n\n"
                f"Silakan tekan tombol WhatsApp di bawah untuk mengirimkan foto referensi atau ukuran yang diinginkan kepada {settings.company_whatsapp_label}."
            )
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent="pemesanan_nota",
                intent_confidence=1.0,
                routed_to="whatsapp_order_handoff",
                answer=custom_text,
                provider="custom_order_guide",
                is_fallback=False,
                whatsapp_handoff_url=wa_custom,
            )

        # 3. Lokasi Bengkel / Alamat / Jam Operasional
        if intent == "location_hours":
            loc_text = (
                "Informasi lokasi dan jam kerja Kerajinan Maltajaya:\n"
                "• Lokasi bengkel & gudang: Bantul, Daerah Istimewa Yogyakarta.\n"
                "• Jam operasional: Senin–Sabtu, pukul 08.00–16.00 WIB (Minggu dan hari libur nasional tutup).\n"
                "• Pengambilan & pengiriman: Pesanan dapat diambil langsung ke gudang menggunakan armada sendiri maupun dikirim ke seluruh Indonesia dengan pengamanan peti kayu."
            )
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent="info_pengiriman_prosedur",
                intent_confidence=1.0,
                routed_to="rag_knowledge_base",
                answer=loc_text,
                provider="workshop_info",
                is_fallback=False,
                whatsapp_handoff_url=None,
            )

        # 4. Cek Ketersediaan Produk & Stok -> Live Stock Banding + FAISS RAG
        if intent == "tanya_produk_stok":
            stock_info = self.stock_service.search_availability(clean_q, settings=settings, max_results=12)
            rag_hits = self.rag_service.retrieve(clean_q, settings=settings, top_k=2)
            ans_text, prov, is_fb = self._format_stock_response(
                query=clean_q,
                stock_info=stock_info,
                rag_hits=rag_hits,
                settings=settings,
            )
            show_wa = None if stock_info.get("query_mode") == "non_sculpture_item" else stock_info["whatsapp_handoff_url"]
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent="tanya_produk_stok",
                intent_confidence=confidence,
                routed_to="live_stock_and_rag",
                answer=ans_text,
                provider=prov,
                is_fallback=is_fb,
                whatsapp_handoff_url=show_wa,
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

        # 5. Pertanyaan Harga, Pembayaran/Tempo, atau Cara Pemesanan
        if intent == "pemesanan_nota":
            stock_info = self.stock_service.search_availability(clean_q, settings=settings, max_results=3)
            wa_url = stock_info["whatsapp_handoff_url"]
            matched = stock_info["matched_items"]
            q_mode = stock_info.get("query_mode")

            asks_price = any(w in norm_q for w in ("harga", "pricelist", "ongkir", "biaya", "diskon", "grosir"))
            asks_payment_tempo = any(w in norm_q for w in ("tempo", "termin", "cicil", "cicilan", "transfer", "rekening", "dp", "pembayaran"))
            is_how_to_order = any(w in norm_q for w in ("bagaimana", "cara", "prosedur", "langkah"))

            if asks_payment_tempo and not asks_price:
                answer_text = (
                    "Ketentuan pembayaran pesanan di Maltajaya:\n"
                    "1. Pemesanan umum, gereja, maupun pembelian awal dilayani dengan pembayaran tunai/transfer setelah rincian nota dan ongkos kirim disepakati.\n"
                    "2. Khusus toko rohani langganan tetap yang telah terdaftar, tersedia fasilitas pembayaran nota tempo sesuai kesepakatan jatuh tempo.\n\n"
                    f"Silakan tekan tombol WhatsApp di bawah untuk konfirmasi pesanan bersama {settings.company_whatsapp_label}."
                )
            elif is_how_to_order and q_mode == "broad_overview":
                answer_text = (
                    "Cara pemesanan produk di Maltajaya:\n"
                    "1. Sampaikan nama patung atau salib beserta ukuran dan jumlah yang dibutuhkan (termasuk bila ingin ukuran atau warna custom).\n"
                    "2. Admin akan menginformasikan rincian harga, ongkos kirim, serta pilihan pembayaran (tunai atau tempo bagi toko langganan).\n"
                    "3. Setelah disepakati, pesanan langsung dibuatkan nota resmi untuk segera dikemas dan dikirim.\n\n"
                    f"Silakan tekan tombol WhatsApp di bawah untuk langsung terhubung dengan {settings.company_whatsapp_label}."
                )
            elif asks_price:
                item_line = ""
                if matched and q_mode == "specific_search":
                    top_m = matched[0]
                    item_line = f"Status stok {top_m['display_label']}: {top_m['availability_text']}.\n\n"
                answer_text = (
                    f"{item_line}"
                    "Rincian harga menyesuaikan ukuran, pilihan warna/rias (seperti klasik, mutiara, atau batik tulis), "
                    "serta jumlah pengambilan (satuan maupun harga khusus toko langganan).\n\n"
                    f"Silakan tekan tombol WhatsApp di bawah agar {settings.company_whatsapp_label} dapat langsung mengirimkan daftar harga dan hitungan ongkos kirimnya."
                )
            else:
                item_summary = ""
                if matched and q_mode == "specific_search":
                    top_m = matched[0]
                    item_summary = f"Produk yang ditanyakan: {top_m['display_label']} ({top_m['availability_text']}).\n\n"
                answer_text = (
                    f"{item_summary}"
                    "Untuk informasi harga, perhitungan ongkos kirim ekspedisi, "
                    f"serta pembuatan nota pesanan, silakan lanjutkan melalui tombol WhatsApp {settings.company_whatsapp_label} di bawah."
                )

            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent="pemesanan_nota",
                intent_confidence=confidence,
                routed_to="whatsapp_order_handoff",
                answer=answer_text,
                provider=stock_info["source_mode"],
                is_fallback=False,
                whatsapp_handoff_url=wa_url,
                matched_products=[MatchedProductItem(**m) for m in matched],
            )

        # 6. Pertanyaan Pengiriman, Packing Peti Kayu, Estimasi Pengerjaan, & Perawatan -> FAISS RAG
        rag_res = self.rag_service.answer_question(clean_q, settings=settings, top_k=3)
        return AssistantQueryResult(
            query=clean_q,
            refused_out_of_context=False,
            detected_intent="info_pengiriman_prosedur",
            intent_confidence=confidence,
            routed_to="rag_knowledge_base",
            answer=str(rag_res["answer"]),
            provider=str(rag_res["provider"]),
            is_fallback=bool(rag_res["is_fallback"]),
            whatsapp_handoff_url=None,
            sources=[RagSourceItem(**s) for s in rag_res["sources"]],
        )
