import re
from typing import Set, Tuple

from app.ml.text_utils import normalize_indonesian_text

POLITE_REFUSAL_MESSAGE = (
    "Mohon maaf, saya hanya membantu informasi seputar katalog patung dan salib Maltajaya, "
    "ketersediaan stok, pesanan custom, pengemasan dan pengiriman, cara pemesanan, serta penyampaian keluhan pesanan."
)

GREETING_WORDS: Set[str] = {
    "halo", "hai", "hi", "hello", "permisi", "selamat", "pagi", "siang", "sore", "malam",
    "assalamualaikum", "salam", "syalom", "shalom", "berkah", "dalem", "terima", "kasih",
    "makasih", "thanks", "thank", "tes", "test", "ping",
}

DOMAIN_KEYWORDS: Set[str] = {
    # Identitas & lokasi usaha
    "maltajaya", "malta", "bantul", "yogyakarta", "gudang", "workshop", "bengkel", "pabrik",
    "pengrajin", "perajin", "kerajinan", "studio", "alamat", "lokasi", "buka", "tutup", "jam",
    "operasional", "kantor", "toko", "gereja", "paroki", "kapel", "gua", "biara", "susteran",
    "seminari", "koperasi", "sekolah",
    # Kategori, tokoh, & seri produk
    "patung", "salib", "rohani", "katolik", "kristen", "liturgi", "doa",
    "maria", "bunda", "fatima", "lourdes", "karmel", "carmel", "larantuka", "rosa", "mystica",
    "yesus", "jesus", "kristus", "kudus", "hati", "kerahiman", "ilahi", "gembala", "ecce", "homo",
    "keluarga", "pieta", "perjamuan", "natal", "kandang", "palungan", "jalan", "stasi",
    "santo", "santa", "st", "yosef", "yoseph", "yusuf", "antonius", "fransiskus", "theresia",
    "mikael", "michael", "gabriel", "rafael", "malaikat", "angel", "lilin",
    "altar", "dinding", "gantung", "meja", "duduk", "benedict", "benediktus", "medali", "korpus",
    "rosario", "alkitab", "hosti", "piala", "kasula",
    # Material, warna, ukuran, & kustomisasi
    "fiberglass", "fiber", "resin", "kayu", "jati", "sono", "sonokeling", "hitam", "eboni",
    "batik", "tulis", "klasik", "ivory", "mutiara", "putih", "biru", "coklat", "gold", "emas",
    "silver", "perak", "tembaga", "fosfor", "polos", "warna", "cat", "lukis", "rias", "ukir",
    "ukuran", "tinggi", "besar", "kecil", "mini", "cm", "meter",
    "custom", "request", "desain", "model", "bentuk", "khusus", "bikin", "buatkan", "cetak",
    # Stok, harga, pemesanan, & pembayaran
    "stok", "stock", "ready", "tersedia", "kosong", "habis", "preorder", "inden",
    "pcs", "unit", "buah", "biji", "lusin", "set", "paket", "partai",
    "katalog", "produk", "kode", "sku", "barang", "varian", "koleksi", "jenis", "macam",
    "jual", "jualan", "punya", "sedia", "cari",
    "pesan", "order", "beli", "pemesanan", "pembelian", "ambil", "borong", "reseller",
    "harga", "biaya", "ongkos", "diskon", "potongan", "grosir", "ecer", "eceran",
    "mitra", "rekanan", "langganan", "nota", "invoice", "kuitansi",
    "tunai", "cash", "transfer", "rekening", "dp", "cicil", "cicilan", "tempo", "termin", "piutang",
    "admin", "whatsapp", "kontak", "nomor", "telepon",
    # Pengemasan, pengiriman, perawatan, & keluhan
    "packing", "kemas", "pengemasan", "peti", "kardus", "bubble", "aman",
    "pengiriman", "kirim", "kiriman", "antar", "jemput", "ekspedisi", "kargo", "ongkir",
    "luar", "pulau", "kota", "jawa", "sumatera", "kalimantan", "sulawesi", "papua", "bali", "ntt",
    "produksi", "pengerjaan", "proses", "lama", "estimasi", "qc", "quality", "merawat", "perawatan",
    "komplain", "keluhan", "masukan", "ulasan", "kendala", "rusak", "retak", "patah", "pecah",
    "cacat", "lecet", "mengelupas", "terlambat", "telat", "selisih", "kurang", "salah",
    "klaim", "retur", "ganti", "perbaikan", "owner", "manajer", "pemilik", "mahmudi",
}

OUT_OF_CONTEXT_KEYWORDS: Set[str] = {
    "resep", "masak", "nasi", "goreng", "rendang", "bumbu", "kuliner", "restoran",
    "presiden", "pemilu", "pilpres", "politik", "menteri", "dpr", "gubernur",
    "sepak", "bola", "liga", "gol", "timnas", "persib", "badminton", "motogp",
    "cuaca", "hujan", "mendung", "gempa", "prakiraan",
    "ramalan", "zodiak", "horoskop", "jodoh", "asmara",
    "bitcoin", "kripto", "crypto", "saham", "forex", "trading", "pinjol", "slot", "judi",
    "film", "bioskop", "netflix", "lagu", "konser", "artis", "selebriti", "drakor",
    "wisata", "hotel", "pantai", "pesawat", "liburan", "staycation",
    "dokter", "obat", "demam", "penyakit", "vitamin", "diet", "apotek", "gejala",
    "integral", "trigonometri", "fisika", "kimia", "biologi", "planet", "aljabar",
    "javascript", "python", "coding", "minecraft", "valorant", "pubg", "legends", "roblox",
    "puisi", "cerpen", "dongeng", "pantun", "lelucon", "tebak", "kucing", "anjing",
}

WEAK_CONTEXT_ONLY_WORDS: Set[str] = {
    "yogyakarta", "bantul", "jawa", "sumatera", "kalimantan", "sulawesi", "papua", "bali", "ntt",
    "luar", "pulau", "kota", "jam", "buka", "tutup", "jalan", "hati", "keluarga",
    "putih", "hitam", "biru", "coklat", "besar", "kecil", "tinggi", "lama", "aman",
    "ambil", "punya", "cari", "salah", "kurang", "partai",
}

SKU_INLINE_RE = re.compile(r"\b(?:p|pm|pml|pmt|py|pkk|pss|ppt|prj|pnt|ptl|s|sdk|smk|sbd|sbm|smm)-\d{2,4}\b", re.IGNORECASE)
SIZE_INLINE_RE = re.compile(r"\b\d{1,3}\s*(?:cm|meter|m)\b", re.IGNORECASE)


def is_pure_greeting_or_thanks(query: str) -> Tuple[bool, str]:
    normalized = normalize_indonesian_text(query)
    tokens = set(normalized.split())
    if not tokens:
        return False, ""
    has_domain_question = bool(tokens.intersection(DOMAIN_KEYWORDS - {"maltajaya", "bantul", "admin", "pak", "bu"}))
    if has_domain_question:
        return False, ""
    if tokens.intersection({"terima", "kasih", "makasih", "thanks", "thank"}):
        return True, "thanks"
    if tokens.intersection(GREETING_WORDS) and len(tokens) <= 6:
        return True, "greeting"
    return False, ""


def check_operational_context(query: str) -> Tuple[bool, str]:
    """Validasi apakah pesan relevan dengan produk, stok, custom, pengiriman, pemesanan, atau keluhan Maltajaya."""
    raw_str = str(query or "")
    normalized = normalize_indonesian_text(raw_str)
    tokens = set(normalized.split())

    if not tokens:
        return False, "Pertanyaan kosong atau tidak memuat kata yang bermakna."

    is_greet, _ = is_pure_greeting_or_thanks(raw_str)
    if is_greet:
        return True, "Sapaan atau ucapan terima kasih pelanggan."

    has_sku_or_size = bool(SKU_INLINE_RE.search(raw_str) or SIZE_INLINE_RE.search(raw_str))
    domain_hits = tokens.intersection(DOMAIN_KEYWORDS)
    if "politik" in tokens or "pemilu" in tokens or "presiden" in tokens:
        domain_hits = domain_hits - {"partai"}

    ooc_hits = tokens.intersection(OUT_OF_CONTEXT_KEYWORDS)
    strong_domain_hits = domain_hits - WEAK_CONTEXT_ONLY_WORDS

    if ooc_hits and not strong_domain_hits and not has_sku_or_size:
        matched = ", ".join(sorted(ooc_hits)[:3])
        return False, f"Terdeteksi topik di luar konteks layanan katalog Maltajaya ({matched})."

    if not domain_hits and not has_sku_or_size:
        return False, "Pertanyaan berada di luar konteks produk dan layanan Maltajaya."

    if len(ooc_hits) > len(strong_domain_hits) and not has_sku_or_size:
        return False, "Topik utama pertanyaan berada di luar konteks layanan Maltajaya."

    return True, "Pertanyaan relevan dengan konteks produk dan layanan Maltajaya."
