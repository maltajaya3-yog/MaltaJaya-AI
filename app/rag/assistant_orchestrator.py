import logging
import re
from typing import Any, Dict, List, Optional, Tuple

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
    BROAD_OVERVIEW_PATTERNS,
    NON_ENTITY_FOLLOWERS,
    QTY_PATTERN,
    SIZE_PATTERN,
    SKU_PATTERN,
    SYNONYM_MAP,
    LiveStockBandingService,
    build_whatsapp_handoff_url,
)

logger = logging.getLogger(__name__)

STOCK_CONCIERGE_SYSTEM_PROMPT = """Anda adalah pelayan katalog Kerajinan Maltajaya.
Jawab pertanyaan pelanggan atau toko langganan berdasarkan DATA KETERSEDIAAN PRODUK dan DOKUMEN RUJUKAN yang diberikan.

Aturan wajib:
1. Gunakan Bahasa Indonesia sehari-hari yang sopan, hangat, sederhana, dan ringkas (hindari istilah teknis seperti B2B, real-time, atau Nota A4; cukup sebut nota pesanan).
2. Tampilkan daftar produk secara bersih hanya berupa Nama Produk (Bahan, Ukuran) tanpa kode SKU internal seperti [P-001] dan tanpa menebak harga per SKU maupun jumlah stok gudang.
3. Sampaikan juga bahwa selain produk katalog, Maltajaya melayani pesanan custom (ukuran, warna/motif lukis batik tulis, maupun desain khusus).
4. JANGAN menulis URL mentah atau simbol Markdown (** atau *) di dalam teks jawaban.
"""

DAMAGE_WORD_RE = re.compile(
    r"\b(?:rusak|retak|patah|pecah|cacat|lecet|mengelupas)\b"
)
STRONG_COMPLAINT_CUE_RE = re.compile(
    r"\b(?:komplain|keluhan|klaim|retur|kecewa|salah\s+kirim|kurang\s+barang|"
    r"kiriman\s+(?:kemarin|kami|saya)|pesanan\s+(?:kami|saya)|waktu\s+dibuka|pas\s+dibuka|saat\s+dibuka|"
    r"kurang\s+\d+\s*(?:patung|salib|pcs|buah|unit))\b"
)
HYPOTHETICAL_SAFETY_CUE_RE = re.compile(
    r"\b(?:kalau|jika|misal|misalkan|seandainya|umpama|nanti|takut|khawatir|"
    r"garansi|jaminan|asuransi|biar\s+tidak|agar\s+tidak|supaya\s+tidak|aman\s+tidak)\b"
)
CUSTOM_CUE_RE = re.compile(
    r"\b(?:custom|request|desain\s+sendiri|model\s+sendiri|bentuk\s+khusus|ukuran\s+khusus|"
    r"warna\s+khusus|bikin\s+khusus|sesuai\s+foto|sesuai\s+gambar|ukir\s+khusus)\b"
)
LOCATION_HOURS_CUE_RE = re.compile(
    r"\b(?:alamat|lokasi|jam\s+buka|jam\s+kerja|jam\s+operasional|buka\s+jam|tutup\s+jam|"
    r"hari\s+(?:minggu|sabtu|senin|jumat)\s+buka|buka\s+hari|ambil\s+sendiri|ambil\s+langsung|"
    r"jemput\s+langsung|datang\s+langsung|dimana\s+(?:gudang|bengkel|toko|workshop|maltajaya))\b"
)
SIZE_RANGE_CUE_RE = re.compile(
    r"\b(?:paling\s+kecil|terkecil|paling\s+besar|terbesar|ukuran\s+paling|tinggi\s+maksimal|"
    r"maksimal\s+ukuran|minimal\s+ukuran|ukuran\s+berapa\s+sampai\s+berapa)\b"
)
PHOTO_CATALOG_CUE_RE = re.compile(
    r"\b(?:minta\s+foto|lihat\s+foto|ada\s+foto|kirim\s+foto|foto\s+produk|foto\s+asli|"
    r"gambar\s+produk|lihat\s+gambar|katalog\s+pdf|file\s+katalog|brosur)\b"
)
OUTDOOR_MATERIAL_COLOR_CUE_RE = re.compile(
    r"\b(?:bahan\s+apa|terbuat\s+dari|material\s+apa|kayu\s+apa\s+aja|kayu\s+apa\s+saja|"
    r"pilihan\s+warna|warna\s+apa\s+aja|warna\s+apa\s+saja|ada\s+warna\s+apa|"
    r"outdoor|luar\s+ruangan|tahan\s+hujan|tahan\s+panas|kehujanan|kepanasan|kuat\s+di\s+luar)\b"
)
CONTACT_ADMIN_CUE_RE = re.compile(
    r"\b(?:nomor\s+whatsapp|nomor\s+admin|nomor\s+telepon|kontak\s+admin|kontak\s+whatsapp|"
    r"minta\s+nomor|hubungi\s+siapa|chat\s+admin)\b"
)
SHIPPING_CARE_CUE_RE = re.compile(
    r"\b(?:pengemasan|peti\s+kayu|bubble|pengiriman|kirim\s+ke|luar\s+pulau|"
    r"ekspedisi|kargo|berapa\s+lama|lama\s+pengerjaan|estimasi\s+pengerjaan|"
    r"perawatan|membersihkan)\b"
)
EXPLICIT_PRICE_ORDER_CUE_RE = re.compile(
    r"\b(?:harga|pricelist|murah|mahal|termurah|termahal|berapaan|kisaran|budget|bujet|rupiah|"
    r"ongkir|biaya|diskon|potongan|grosir|reseller|ecer|eceran|satuan|"
    r"minimal\s+order|minimal\s+beli|minimal\s+pesan|minimum\s+order|"
    r"cara\s+pesan|cara\s+memesan|cara\s+order|cara\s+beli|prosedur\s+pemesanan|langkah\s+pemesanan|"
    r"bayar|pembayaran|tempo|termin|cicil|cicilan|transfer|rekening|cod|dp|"
    r"mau\s+pesan|ingin\s+pesan|ingin\s+memesan|mau\s+beli|mau\s+order|"
    r"kena\s+berapa|habis\s+berapa|mulai\s+berapa|mulai\s+dari\s+berapa)\b"
)
NON_PRICE_BERAPA_RE = re.compile(
    r"\b(?:ukuran\s+berapa|berapa\s+cm|berapa\s+meter|berapa\s+m\b|tinggi\s+berapa|berat\s+berapa|"
    r"berapa\s+lama|berapa\s+hari|berapa\s+minggu|jam\s+berapa|buka\s+jam|tutup\s+jam|"
    r"ada\s+berapa|berapa\s+macam|berapa\s+jenis|berapa\s+banyak|berapa\s+varian|berapa\s+stasi|"
    r"isi\s+berapa|berapa\s+pcs|berapa\s+buah|berapa\s+unit|berapa\s+biji|nomor\s+berapa)\b"
)
STOCK_CATALOG_CUE_RE = re.compile(
    r"\b(?:ada|jual|sedia|punya|cari|koleksi|katalog|ready|tersedia|stok|stock|ukuran\s+berapa|"
    r"patung|salib|lilin|perjamuan|natal|pieta|rosario|alkitab|buku|hosti|kasula)\b"
)

CHEAPEST_CUE_RE = re.compile(r"\b(?:paling\s+murah|termurah|murah\s+berapa|mulai\s+(?:dari\s+)?berapa)\b")
MOST_EXPENSIVE_CUE_RE = re.compile(r"\b(?:paling\s+mahal|termahal|mahal\s+berapa|tertinggi\s+berapa)\b")
RANGE_BUDGET_CUE_RE = re.compile(r"\b(?:kisaran|budget|bujet|berapaan|ribu|rb|juta|jt|rupiah)\b")
MIN_ORDER_SATUAN_CUE_RE = re.compile(
    r"\b(?:minimal\s+order|minimal\s+beli|minimal\s+pesan|minimum\s+order|beli\s+satuan|pesan\s+satuan|ecer|eceran|ketengan)\b"
)
COD_CUE_RE = re.compile(r"\b(?:cod|bayar\s+di\s+tempat)\b")

ELLIPTICAL_CATEGORY_SWITCH_RE = re.compile(
    r"^(?:kalau|terus|lalu|untuk)?\s*(?:yang\s+)?(?:patung|salib)(?:\s+(?:bagaimana|berapa|apa\s+aja|apa\s+saja|sih|ya|kak|min))?\s*$"
)


def _is_real_complaint(norm_q: str) -> bool:
    if STRONG_COMPLAINT_CUE_RE.search(norm_q):
        return True
    if DAMAGE_WORD_RE.search(norm_q) and not HYPOTHETICAL_SAFETY_CUE_RE.search(norm_q):
        return True
    return False


def _is_hypothetical_warranty(norm_q: str) -> bool:
    if "garansi" in norm_q or "asuransi" in norm_q:
        return True
    if DAMAGE_WORD_RE.search(norm_q) and HYPOTHETICAL_SAFETY_CUE_RE.search(norm_q):
        return True
    return False


def _is_price_or_order_query(norm_q: str, has_active_context: bool = False) -> bool:
    if EXPLICIT_PRICE_ORDER_CUE_RE.search(norm_q):
        return True
    if "berapa" in norm_q and not NON_PRICE_BERAPA_RE.search(norm_q):
        tokens = set(norm_q.split())
        if has_active_context or tokens.intersection(
            {"patung", "salib", "maria", "yesus", "yosef", "antonius", "pieta", "keluarga", "lilin", "perjamuan", "natal", "stasi", "jati", "sono", "benedict", "itu", "ini"}
        ):
            return True
    return False


def _classify_price_submode(norm_q: str) -> str:
    has_cheap = bool(CHEAPEST_CUE_RE.search(norm_q) or ("murah" in norm_q and "mahal" not in norm_q))
    has_exp = bool(MOST_EXPENSIVE_CUE_RE.search(norm_q) or ("mahal" in norm_q and "murah" not in norm_q))
    if has_cheap and not has_exp:
        return "cheapest"
    if has_exp and not has_cheap:
        return "most_expensive"
    if (has_cheap and has_exp) or RANGE_BUDGET_CUE_RE.search(norm_q):
        return "range"
    return "general"


class PartnerAssistantOrchestrator:
    """Orkestrator percakapan katalog Maltajaya: Multi-turn Context, Guardrail, Stock RAG, & WA Handoff."""

    def __init__(
        self,
        nlp_service: PartnerNLPService,
        rag_service: InternalRAGService,
        stock_service: LiveStockBandingService,
    ) -> None:
        self.nlp_service = nlp_service
        self.rag_service = rag_service
        self.stock_service = stock_service

    def _extract_prior_context(
        self,
        history: Optional[List[Dict[str, Any]]],
        catalog_vocab: set,
    ) -> Dict[str, Any]:
        ctx: Dict[str, Any] = {
            "has_context": False,
            "prior_category": None,
            "prior_entity_phrase": None,
            "prior_topic": None,
            "prior_price_submode": None,
        }
        if not history:
            return ctx

        user_msgs: List[str] = []
        for turn in history[-8:]:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("sender") or "").lower()
            content = str(turn.get("content") or turn.get("text") or "").strip()
            if role == "user" and content:
                is_greet, _ = is_pure_greeting_or_thanks(content)
                in_ctx, _ = check_operational_context(content, has_active_context=True)
                if not is_greet and in_ctx:
                    user_msgs.append(content)

        if not user_msgs:
            return ctx

        ctx["has_context"] = True
        last_norm = normalize_indonesian_text(user_msgs[-1])
        if _is_price_or_order_query(last_norm, has_active_context=True):
            ctx["prior_topic"] = "price"
            ctx["prior_price_submode"] = _classify_price_submode(last_norm)
        elif CUSTOM_CUE_RE.search(last_norm):
            ctx["prior_topic"] = "custom"
        elif SHIPPING_CARE_CUE_RE.search(last_norm):
            ctx["prior_topic"] = "shipping"
        else:
            ctx["prior_topic"] = "stock"

        for prev_raw in reversed(user_msgs):
            p_norm = normalize_indonesian_text(prev_raw)
            p_tokens = p_norm.split()
            if ctx["prior_category"] is None:
                if "patung" in p_tokens and "salib" not in p_tokens:
                    ctx["prior_category"] = "patung"
                elif "salib" in p_tokens and "patung" not in p_tokens:
                    ctx["prior_category"] = "salib"

            if ctx["prior_entity_phrase"] is None:
                stripped = SIZE_PATTERN.sub(" ", prev_raw)
                stripped = QTY_PATTERN.sub(" ", stripped)
                s_norm = normalize_indonesian_text(stripped)
                entity_toks: List[str] = []
                for tok in s_norm.split():
                    canon = SYNONYM_MAP.get(tok, tok)
                    if canon in {"patung", "salib"} or (
                        canon in catalog_vocab and canon not in NON_ENTITY_FOLLOWERS
                    ):
                        entity_toks.append(canon)
                sku_m = SKU_PATTERN.findall(prev_raw)
                if sku_m or any(t not in {"patung", "salib"} for t in entity_toks):
                    phrase_parts = [s.upper() for s in sku_m] + entity_toks
                    ctx["prior_entity_phrase"] = " ".join(dict.fromkeys(phrase_parts))

        return ctx

    def _resolve_effective_intent(
        self,
        norm_q: str,
        ml_intent: str,
        prior_ctx: Dict[str, Any],
    ) -> str:
        if _is_real_complaint(norm_q):
            return "keluhan_komplain"
        if _is_hypothetical_warranty(norm_q):
            return "warranty_safety"
        if CUSTOM_CUE_RE.search(norm_q):
            return "custom_order"
        if LOCATION_HOURS_CUE_RE.search(norm_q):
            return "location_hours"
        if PHOTO_CATALOG_CUE_RE.search(norm_q):
            return "photo_catalog_request"
        if CONTACT_ADMIN_CUE_RE.search(norm_q) and not EXPLICIT_PRICE_ORDER_CUE_RE.search(norm_q):
            return "whatsapp_contact_request"
        if (
            ELLIPTICAL_CATEGORY_SWITCH_RE.match(norm_q)
            and prior_ctx.get("prior_topic") == "price"
        ):
            return "pemesanan_nota"
        if _is_price_or_order_query(norm_q, has_active_context=bool(prior_ctx.get("has_context"))):
            return "pemesanan_nota"
        if SIZE_RANGE_CUE_RE.search(norm_q):
            return "size_range_info"
        if OUTDOOR_MATERIAL_COLOR_CUE_RE.search(norm_q):
            return "material_color_outdoor_info"
        if SHIPPING_CARE_CUE_RE.search(norm_q):
            return "info_pengiriman_prosedur"
        if STOCK_CATALOG_CUE_RE.search(norm_q) or prior_ctx.get("prior_entity_phrase"):
            return "tanya_produk_stok"
        if ml_intent == "keluhan_komplain":
            return "tanya_produk_stok"
        return ml_intent

    def _format_price_order_response(
        self,
        clean_q: str,
        norm_q: str,
        stock_info: dict,
        prior_ctx: Dict[str, Any],
        settings: Settings,
    ) -> Tuple[str, str]:
        wa_url = stock_info["whatsapp_handoff_url"]
        matched = stock_info["matched_items"]
        q_mode = stock_info.get("query_mode")

        # Tentukan kategori aktif (patung / salib / keduanya) dari pesan saat ini atau giliran sebelumnya
        tokens = set(norm_q.split())
        if "patung" in tokens and "salib" not in tokens:
            target_cat = "patung"
        elif "salib" in tokens and "patung" not in tokens:
            target_cat = "salib"
        else:
            target_cat = prior_ctx.get("prior_category") or "patung_dan_salib"

        # 1. COD / Bayar di Tempat
        if COD_CUE_RE.search(norm_q):
            text = (
                "Untuk pengiriman melalui ekspedisi kargo maupun luar kota, pembayaran dilakukan melalui transfer rekening "
                "setelah rincian nota pesanan dan ongkos kirim disepakati (belum melayani COD melalui kurir).\n\n"
                "Pembayaran langsung di tempat dapat dilakukan apabila pesanan diambil sendiri ke gudang Maltajaya di Bantul, "
                "sedangkan fasilitas nota tempo tersedia khusus bagi toko rohani langganan tetap.\n\n"
                f"Silakan tekan tombol WhatsApp di bawah untuk konfirmasi pemesanan bersama {settings.company_whatsapp_label}."
            )
            return text, wa_url

        # 2. Minimal Order / Pembelian Satuan (Ecer) vs Grosir
        if MIN_ORDER_SATUAN_CUE_RE.search(norm_q) and "harga" not in norm_q:
            text = (
                "Pemesanan di Maltajaya tidak mengharuskan batas jumlah minimum besar:\n"
                "• Pembelian satuan (ecer) tetap dilayani untuk kebutuhan doa keluarga maupun pribadi.\n"
                "• Pembelian jumlah banyak (grosir) untuk toko rohani, gereja, paroki, atau sekolah mendapatkan harga khusus rekanan.\n\n"
                f"Silakan tekan tombol WhatsApp di bawah untuk mengonfirmasi barang dan jumlah pesanan bersama {settings.company_whatsapp_label}."
            )
            return text, wa_url

        # 3. Ketentuan Pembayaran / Nota Tempo / Transfer / DP
        asks_payment_tempo = any(
            w in tokens for w in ("tempo", "termin", "cicil", "cicilan", "transfer", "rekening", "dp", "pembayaran")
        )
        asks_price_word = any(
            w in tokens for w in ("harga", "pricelist", "murah", "mahal", "termurah", "termahal", "berapaan", "kisaran", "budget", "bujet")
        )
        if asks_payment_tempo and not asks_price_word:
            text = (
                "Ketentuan pembayaran pesanan di Maltajaya:\n"
                "1. Pemesanan umum, gereja, maupun pembelian awal dilayani dengan pembayaran tunai/transfer setelah rincian nota dan ongkos kirim disepakati.\n"
                "2. Khusus toko rohani langganan tetap yang telah terdaftar, tersedia fasilitas pembayaran nota tempo sesuai kesepakatan jatuh tempo.\n\n"
                f"Silakan tekan tombol WhatsApp di bawah untuk konfirmasi pesanan bersama {settings.company_whatsapp_label}."
            )
            return text, wa_url

        # 4. Prosedur / Cara Pemesanan Umum
        is_how_to_order = any(w in tokens for w in ("bagaimana", "cara", "prosedur", "langkah"))
        if is_how_to_order and q_mode == "broad_overview" and not asks_price_word:
            text = (
                "Cara pemesanan produk di Maltajaya:\n"
                "1. Sampaikan nama patung atau salib beserta ukuran dan jumlah yang dibutuhkan (termasuk bila ingin ukuran atau warna custom).\n"
                "2. Admin akan menginformasikan rincian harga, ongkos kirim, serta pilihan pembayaran (tunai atau tempo bagi toko langganan).\n"
                "3. Setelah disepakati, pesanan langsung dibuatkan nota resmi untuk segera dikemas dan dikirim.\n\n"
                f"Silakan tekan tombol WhatsApp di bawah untuk langsung terhubung dengan {settings.company_whatsapp_label}."
            )
            return text, wa_url

        # 5. Pertanyaan Paling Murah / Paling Mahal / Kisaran Harga Umum (tanpa menyebut tokoh spesifik)
        submode = _classify_price_submode(norm_q)
        if submode == "general" and ELLIPTICAL_CATEGORY_SWITCH_RE.match(norm_q):
            submode = prior_ctx.get("prior_price_submode") or "range"

        if q_mode == "broad_overview" and submode in {"cheapest", "most_expensive", "range"}:
            cat_label = "patung" if target_cat == "patung" else ("salib" if target_cat == "salib" else "patung dan salib")
            wa_range = build_whatsapp_handoff_url(
                settings.company_whatsapp_number,
                f"Halo {settings.company_whatsapp_label}, saya ingin menanyakan daftar harga {cat_label} di Maltajaya ({clean_q[:90]}).",
            )
            if submode == "cheapest":
                if target_cat == "salib":
                    text = (
                        "Untuk koleksi salib paling terjangkau di Maltajaya, tersedia salib gantung dan salib meja kayu ukuran mini "
                        "(mulai tinggi 15–20 cm berbahan kayu jati, sono, atau kayu hitam) dengan kisaran harga mulai belasan hingga puluhan ribu rupiah per buah.\n\n"
                        "Rincian harga pasti menyesuaikan ukuran, jenis kayu, serta jumlah pengambilan (satuan maupun harga grosir toko rohani). "
                        f"Silakan tekan tombol WhatsApp di bawah untuk mendapatkan daftar harga dari {settings.company_whatsapp_label}."
                    )
                elif target_cat == "patung":
                    text = (
                        "Untuk koleksi patung paling terjangkau di Maltajaya, tersedia seri patung ukuran kecil/meja "
                        "(mulai tinggi 4–15 cm) dengan kisaran harga mulai puluhan ribu rupiah per buah.\n\n"
                        "Rincian harga pasti menyesuaikan model tokoh, pilihan warna (polos, klasik, ivory, mutiara, atau batik tulis), "
                        f"serta jumlah pengambilan (satuan maupun harga khusus toko rohani/gereja). Silakan tekan tombol WhatsApp di bawah untuk info daftar harga bersama {settings.company_whatsapp_label}."
                    )
                else:
                    text = (
                        "Untuk koleksi paling terjangkau di Maltajaya, tersedia salib kayu mini (15–20 cm) dan patung ukuran kecil/meja (4–15 cm) "
                        "dengan kisaran harga mulai belasan hingga puluhan ribu rupiah per buah.\n\n"
                        f"Silakan tekan tombol WhatsApp di bawah untuk menanyakan daftar harga satuan maupun grosir toko bersama {settings.company_whatsapp_label}."
                    )
                return text, wa_range

            if submode == "most_expensive":
                if target_cat == "salib":
                    text = (
                        "Untuk koleksi salib kayu ukuran terbesar — seperti salib altar atau salib dinding gereja dan kapel hingga tinggi 200–250 cm "
                        "berbahan kayu jati maupun kayu sono pilihan — harganya berada di kisaran ratusan ribu hingga beberapa juta rupiah sesuai ukuran dan detail korpusnya.\n\n"
                        f"Silakan tekan tombol WhatsApp di bawah untuk berkonsultasi mengenai ukuran dan penawaran resmi bersama {settings.company_whatsapp_label}."
                    )
                else:
                    text = (
                        "Untuk koleksi patung ukuran terbesar dan pengerjaan khusus — seperti patung gereja, kapel, atau gua Maria berukuran besar "
                        "(120 cm hingga 300 cm), set perhentian Jalan Salib, maupun patung motif lukis Batik Tulis halus — harganya berada di kisaran jutaan hingga puluhan juta rupiah "
                        "sesuai tinggi patung, kerumitan detail rias, dan spesifikasi custom.\n\n"
                        f"Silakan tekan tombol WhatsApp di bawah untuk berkonsultasi mengenai ukuran dan mendapatkan penawaran resmi dari {settings.company_whatsapp_label}."
                    )
                return text, wa_range

            # submode == "range" (kisaran umum / budget / murah sampai mahal)
            text = (
                "Kisaran umum harga kerajinan di Maltajaya menyesuaikan ukuran dan detail pengerjaan:\n"
                "• Ukuran kecil/meja (patung 4–20 cm atau salib kayu 15–25 cm): mulai belasan hingga puluhan ribu rupiah.\n"
                "• Ukuran sedang rumah/doa keluarga (25–60 cm): kisaran ratusan ribu rupiah sesuai jenis kayu atau rias warna (klasik, ivory, mutiara, maupun batik tulis).\n"
                "• Ukuran besar gereja, kapel, & gua Maria (80–300 cm): kisaran jutaan hingga puluhan juta rupiah.\n\n"
                f"Tersedia harga pembelian satuan maupun harga grosir khusus toko rohani/gereja. Silakan tekan tombol WhatsApp di bawah untuk menanyakan daftar harga sesuai ukuran atau anggaran Anda bersama {settings.company_whatsapp_label}."
            )
            return text, wa_range

        # 6. Pertanyaan Harga Produk Spesifik / Daftar Harga Grosir
        asks_price_general = asks_price_word or ("berapa" in tokens and not NON_PRICE_BERAPA_RE.search(norm_q)) or any(
            w in tokens for w in ("ongkir", "biaya", "diskon", "grosir")
        )
        if asks_price_general:
            item_line = ""
            if matched and q_mode == "specific_search":
                top_m = matched[0]
                item_line = f"Status stok {top_m['display_label']}: {top_m['availability_text']}.\n\n"
            text = (
                f"{item_line}"
                "Rincian harga menyesuaikan ukuran, pilihan warna/rias (seperti klasik, mutiara, atau batik tulis), "
                "serta jumlah pengambilan (satuan maupun harga khusus toko langganan).\n\n"
                f"Silakan tekan tombol WhatsApp di bawah agar {settings.company_whatsapp_label} dapat langsung mengirimkan daftar harga dan hitungan ongkos kirimnya."
            )
            return text, wa_url

        # 7. Niat Pemesanan Langsung (mis. "mau pesan 10 patung maria lourdes 40 cm")
        item_summary = ""
        if matched and q_mode == "specific_search":
            top_m = matched[0]
            item_summary = f"Produk yang ditanyakan: {top_m['display_label']} ({top_m['availability_text']}).\n\n"
        text = (
            f"{item_summary}"
            "Untuk informasi harga, perhitungan ongkos kirim ekspedisi, "
            f"serta pembuatan nota pesanan, silakan lanjutkan melalui tombol WhatsApp {settings.company_whatsapp_label} di bawah."
        )
        return text, wa_url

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

        req_size = stock_info.get("requested_size_hint")
        if req_size and not stock_info.get("exact_size_hit", True):
            alt_text = (
                f"Untuk ukuran {req_size} saat ini sedang tidak tersedia di stok siap kirim, namun dapat kami buatkan "
                f"melalui pesanan cetak atau custom.\n\n"
                f"Sebagai perbandingan, berikut ukuran yang saat ini tersedia pada seri tersebut:\n"
                f"{stock_block}\n\n"
                f"Silakan tekan tombol WhatsApp di bawah untuk memesan ukuran {req_size} atau memilih ukuran yang tersedia bersama {settings.company_whatsapp_label}."
            )
            return alt_text, "live_stock_deterministic", False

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
                        max_output_tokens=380,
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

    def _build_contextual_search_query(
        self,
        clean_q: str,
        norm_q: str,
        prior_ctx: Dict[str, Any],
        catalog_vocab: set,
    ) -> str:
        """Padukan entitas produk dari giliran sebelumnya apabila pesan saat ini bersifat lanjutan (elipsis)."""
        prior_entity = prior_ctx.get("prior_entity_phrase")
        if not prior_entity:
            return clean_q
        if BROAD_OVERVIEW_PATTERNS.search(norm_q) and ("patung" in norm_q or "salib" in norm_q):
            return clean_q
        own_entities = [
            tok
            for tok in norm_q.split()
            if SYNONYM_MAP.get(tok, tok) in catalog_vocab
            and SYNONYM_MAP.get(tok, tok) not in NON_ENTITY_FOLLOWERS
        ]
        if own_entities or SKU_PATTERN.search(clean_q):
            return clean_q
        if "salib" in norm_q and "patung" in prior_entity:
            return clean_q
        if "patung" in norm_q and "salib" in prior_entity:
            return clean_q
        return f"{prior_entity} {clean_q}"

    def handle_query(
        self,
        query: str,
        settings: Settings,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> AssistantQueryResult:
        clean_q = query.strip()

        is_greet, greet_kind = is_pure_greeting_or_thanks(clean_q)
        if is_greet:
            greet_reply = (
                "Sama-sama, terima kasih kembali telah menghubungi Kerajinan Maltajaya. "
                "Silakan ketik kapan saja apabila ada patung atau salib lain yang ingin ditanyakan."
                if greet_kind == "thanks"
                else "Halo, selamat datang di Layanan Katalog Kerajinan Maltajaya. "
                "Silakan ketik nama patung atau salib yang ingin Anda cari, menanyakan kisaran harga, pesanan custom, pengemasan, maupun cara pemesanan."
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

        catalog_vocab = self.stock_service.get_catalog_vocabulary(settings)
        prior_ctx = self._extract_prior_context(history, catalog_vocab)

        in_context, _ = check_operational_context(
            clean_q,
            has_active_context=bool(prior_ctx["has_context"]),
            extra_domain_words=catalog_vocab,
        )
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
        intent = self._resolve_effective_intent(norm_q, ml_intent, prior_ctx)

        # 1. Keluhan Nyata -> Klasifikasi Sentimen + Eskalasi ke Owner (Pak Mahmudi)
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

        # 2. Pertanyaan Pra-Beli: Keamanan Pengiriman / Garansi Jika Pecah di Jalan
        if intent == "warranty_safety":
            safety_text = (
                "Pengiriman patung dan salib dari Maltajaya dilengkapi perlindungan berlapis agar aman sampai tujuan:\n"
                "1. Setiap unit dilapisi plastik pelindung debu, bubble wrap tebal pada bagian rawan (tangan, mahkota, ujung salib), kardus tebal, serta rangka peti kayu untuk pengiriman luar kota dan luar pulau.\n"
                "2. Apabila tetap terjadi kendala kerusakan akibat perjalanan ekspedisi, tersedia jaminan penanganan (perbaikan atau penggantian) cukup dengan mengirimkan foto/video saat peti dibuka beserta nomor nota maksimal 2 x 24 jam setelah barang diterima."
            )
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent="info_pengiriman_prosedur",
                intent_confidence=1.0,
                routed_to="rag_knowledge_base",
                answer=safety_text,
                provider="shipping_warranty_info",
                is_fallback=False,
                whatsapp_handoff_url=None,
            )

        # 3. Pesanan Custom (Ukuran, Warna/Batik Tulis, maupun Model Khusus)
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

        # 4. Lokasi Bengkel / Alamat / Jam Operasional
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

        # 5. Permintaan Foto Produk / Katalog PDF / Kontak WA Admin
        if intent in {"photo_catalog_request", "whatsapp_contact_request"}:
            wa_photo = build_whatsapp_handoff_url(
                settings.company_whatsapp_number,
                f"Halo {settings.company_whatsapp_label}, mohon dibantu foto produk dan informasi katalog Maltajaya ({clean_q[:100]}).",
            )
            if intent == "photo_catalog_request":
                msg_text = (
                    "Layanan chat ini menampilkan daftar seri dan status ketersediaan stok terkini. "
                    "Untuk melihat foto asli tiap produk, detail rias wajah/warna (seperti klasik, ivory, mutiara, atau batik tulis), "
                    f"maupun katalog lengkap, silakan tekan tombol WhatsApp di bawah agar {settings.company_whatsapp_label} dapat langsung mengirimkan fotonya."
                )
            else:
                msg_text = (
                    f"Anda dapat langsung terhubung dengan {settings.company_whatsapp_label} melalui tombol WhatsApp resmi di bawah "
                    "untuk konsultasi produk, foto barang siap kirim, daftar harga, maupun pembuatan nota pesanan."
                )
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent="pemesanan_nota",
                intent_confidence=1.0,
                routed_to="whatsapp_order_handoff",
                answer=msg_text,
                provider="catalog_contact_guide",
                is_fallback=False,
                whatsapp_handoff_url=wa_photo,
            )

        # 6. Rentang Ukuran Terkecil s.d. Terbesar
        if intent == "size_range_info":
            size_text = (
                "Pilihan rentang ukuran kerajinan yang diproduksi di Maltajaya:\n"
                "• Patung rohani fiberglass: mulai ukuran terkecil 4 cm (patung mini/meja) hingga ukuran besar 300 cm (3 meter untuk gereja, kapel, dan gua Maria).\n"
                "• Salib dinding & salib meja kayu: mulai ukuran mini 15 cm hingga salib altar/gereja besar 250 cm (2,5 meter).\n\n"
                "Silakan ketik nama tokoh atau jenis salib beserta ukuran yang Anda cari untuk mengecek stok siap kirimnya."
            )
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent="tanya_produk_stok",
                intent_confidence=1.0,
                routed_to="rag_knowledge_base",
                answer=size_text,
                provider="size_range_guide",
                is_fallback=False,
                whatsapp_handoff_url=None,
            )

        # 7. Informasi Bahan, Pilihan Warna/Batik, & Ketahanan Luar Ruangan (Outdoor)
        if intent == "material_color_outdoor_info":
            asks_outdoor = any(w in norm_q for w in ("outdoor", "luar ruangan", "hujan", "panas", "kehujanan", "kepanasan", "kuat", "tahan"))
            if asks_outdoor:
                spec_text = (
                    "Patung Maltajaya dibuat dari bahan fiberglass (resin) tebal berkualitas yang kokoh ditempatkan di dalam ruangan "
                    "maupun area semi-terbuka seperti gua Maria, kapel, dan taman doa.\n\n"
                    "Apabila patung akan dipasang di ruang terbuka yang terkena panas matahari dan hujan langsung terus-menerus, "
                    "sampaikan kepada Admin saat memesan agar dapat diberikan lapisan pelindung cat khusus luar ruangan."
                )
            else:
                spec_text = (
                    "Spesifikasi bahan dan pilihan warna kerajinan Maltajaya:\n"
                    "• Bahan utama: Patung, relief, dan tempat lilin menggunakan fiberglass pilihan yang halus dan kokoh; sedangkan salib menggunakan Kayu Jati, Kayu Sono (Sonokeling), dan Kayu Hitam.\n"
                    "• Pilihan warna & motif: Klasik, Warna Halus, Putih, Ivory, Mutiara, Biru, Emas, Perak, Tembaga, Fosfor (menyala di ruang gelap), hingga lukis motif Batik Tulis khas Yogyakarta."
                )
            return AssistantQueryResult(
                query=clean_q,
                refused_out_of_context=False,
                detected_intent="info_pengiriman_prosedur",
                intent_confidence=1.0,
                routed_to="rag_knowledge_base",
                answer=spec_text,
                provider="product_material_guide",
                is_fallback=False,
                whatsapp_handoff_url=None,
            )

        # 8. Cek Ketersediaan Produk & Stok -> Live Stock Banding + Konteks Multi-Giliran
        if intent == "tanya_produk_stok":
            search_q = self._build_contextual_search_query(clean_q, norm_q, prior_ctx, catalog_vocab)
            stock_info = self.stock_service.search_availability(search_q, settings=settings, max_results=12)
            rag_hits = self.rag_service.retrieve(search_q, settings=settings, top_k=2)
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

        # 9. Pertanyaan Harga (Murah/Mahal/Kisaran/Spesifik), Minimal Order, COD, Tempo, & Pemesanan
        if intent == "pemesanan_nota":
            # Hanya wariskan entitas produk spesifik bila pengguna tidak sedang menanyakan paling murah/mahal umum
            submode = _classify_price_submode(norm_q)
            search_q = (
                clean_q
                if submode in {"cheapest", "most_expensive"}
                else self._build_contextual_search_query(clean_q, norm_q, prior_ctx, catalog_vocab)
            )
            stock_info = self.stock_service.search_availability(search_q, settings=settings, max_results=3)
            answer_text, wa_url = self._format_price_order_response(
                clean_q=clean_q,
                norm_q=norm_q,
                stock_info=stock_info,
                prior_ctx=prior_ctx,
                settings=settings,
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
                matched_products=[MatchedProductItem(**m) for m in stock_info["matched_items"]],
            )

        # 10. Pertanyaan Pengiriman, Packing Peti Kayu, Estimasi Pengerjaan, & Perawatan -> FAISS RAG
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
