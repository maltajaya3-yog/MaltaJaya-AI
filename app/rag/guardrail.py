from typing import Set, Tuple

from app.ml.text_utils import normalize_indonesian_text

POLITE_REFUSAL_MESSAGE = (
    "Mohon maaf, saya adalah Asisten Layanan Produk & Kemitraan UMKM Kerajinan Maltajaya. "
    "Saya hanya dapat membantu informasi ketersediaan stok patung & salib, spesifikasi bahan, "
    "standar pengemasan dan pengiriman, prosedur pemesanan ke WhatsApp Admin, serta penyampaian "
    "keluhan atau masukan terkait pesanan."
)

DOMAIN_KEYWORDS: Set[str] = {
    "maltajaya",
    "bantul",
    "patung",
    "salib",
    "rohani",
    "maria",
    "fatima",
    "yesus",
    "kudus",
    "yosef",
    "antonius",
    "malaikat",
    "pieta",
    "keluarga",
    "altar",
    "dinding",
    "fiberglass",
    "kayu",
    "jati",
    "stok",
    "stock",
    "ready",
    "tersedia",
    "kosong",
    "preorder",
    "ukuran",
    "cm",
    "meter",
    "pcs",
    "unit",
    "buah",
    "lusin",
    "partai",
    "katalog",
    "produk",
    "kode",
    "sku",
    "barang",
    "pesan",
    "order",
    "beli",
    "pemesanan",
    "pembelian",
    "harga",
    "grosir",
    "mitra",
    "rekanan",
    "toko",
    "gereja",
    "paroki",
    "nota",
    "a4",
    "tunai",
    "tempo",
    "termin",
    "admin",
    "whatsapp",
    "packing",
    "peti",
    "bubble",
    "pengemasan",
    "pengiriman",
    "kirim",
    "ekspedisi",
    "kargo",
    "ongkir",
    "luar",
    "pulau",
    "gudang",
    "workshop",
    "produksi",
    "cetak",
    "cat",
    "rias",
    "qc",
    "quality",
    "komplain",
    "keluhan",
    "masukan",
    "ulasan",
    "rusak",
    "retak",
    "patah",
    "pecah",
    "mengelupas",
    "terlambat",
    "selisih",
    "klaim",
    "ganti",
    "owner",
    "manajer",
    "mahmudi",
    "piutang",
    "merawat",
    "perawatan",
}

OUT_OF_CONTEXT_KEYWORDS: Set[str] = {
    "resep",
    "masak",
    "nasi",
    "goreng",
    "rendang",
    "bumbu",
    "presiden",
    "pemilu",
    "partai",
    "politik",
    "menteri",
    "sepak",
    "bola",
    "liga",
    "gol",
    "timnas",
    "persib",
    "cuaca",
    "hujan",
    "gempa",
    "ramalan",
    "zodiak",
    "bintang",
    "jodoh",
    "bitcoin",
    "kripto",
    "crypto",
    "saham",
    "forex",
    "trading",
    "film",
    "bioskop",
    "lagu",
    "konser",
    "artis",
    "selebriti",
    "wisata",
    "hotel",
    "pantai",
    "tiket",
    "pesawat",
    "liburan",
    "dokter",
    "obat",
    "demam",
    "penyakit",
    "vitamin",
    "diet",
    "integral",
    "trigonometri",
    "fisika",
    "kimia",
    "biologi",
    "planet",
    "javascript",
    "minecraft",
    "valorant",
    "pubg",
    "mobile",
    "legends",
    "puisi",
    "cerpen",
    "dongeng",
    "lelucon",
    "tebak",
}

SKU_INLINE_CHARS = ("p-0", "s-0")


def check_operational_context(query: str) -> Tuple[bool, str]:
    """Validasi apakah pesan relevan dengan layanan produk, stok, pemesanan, atau purnajual Maltajaya."""
    raw_lower = str(query or "").lower()
    normalized = normalize_indonesian_text(query)
    tokens = set(normalized.split())

    if not tokens:
        return False, "Pertanyaan kosong atau tidak memuat kata yang bermakna."

    has_sku = any(code in raw_lower for code in SKU_INLINE_CHARS)
    domain_hits = tokens.intersection(DOMAIN_KEYWORDS)
    # Catatan: kata 'partai' dalam 'partai politik' vs 'partai besar' dibedakan lewat kata pendamping
    if "politik" in tokens or "pemilu" in tokens or "presiden" in tokens:
        domain_hits = domain_hits - {"partai"}

    ooc_hits = tokens.intersection(OUT_OF_CONTEXT_KEYWORDS)
    if "besar" in tokens and "politik" not in tokens and "pemilu" not in tokens:
        ooc_hits = ooc_hits - {"partai"}

    if ooc_hits and not domain_hits and not has_sku:
        matched = ", ".join(sorted(ooc_hits)[:3])
        return False, f"Terdeteksi topik di luar konteks usaha kerajinan Maltajaya ({matched})."

    if not domain_hits and not has_sku:
        return False, "Pertanyaan berada di luar konteks produk dan layanan UMKM Maltajaya."

    if len(ooc_hits) > len(domain_hits) and not has_sku:
        return False, "Topik utama pertanyaan berada di luar konteks usaha Maltajaya."

    return True, "Pertanyaan relevan dengan konteks produk dan layanan kemitraan Maltajaya."
