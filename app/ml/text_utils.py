import re
from typing import Iterable, List

from sklearn.base import BaseEstimator, TransformerMixin

SHORTHAND_MAP = {
    "sdh": "sudah",
    "udah": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "blom": "belum",
    "tdk": "tidak",
    "tak": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "kagak": "tidak",
    "trf": "transfer",
    "tf": "transfer",
    "dpn": "depan",
    "mgg": "minggu",
    "bln": "bulan",
    "tgl": "tanggal",
    "lg": "lagi",
    "krn": "karena",
    "utk": "untuk",
    "buat": "untuk",
    "yg": "yang",
    "dgn": "dengan",
    "ama": "sama",
    "sm": "sama",
    "brg": "barang",
    "byr": "bayar",
    "hub": "hubungi",
    "wa": "whatsapp",
    "nomer": "nomor",
    "no": "nomor",
    "tlp": "telepon",
    "telp": "telepon",
    "skrg": "sekarang",
    "skg": "sekarang",
    "brp": "berapa",
    "gmn": "bagaimana",
    "gimana": "bagaimana",
    "bs": "bisa",
    "bkn": "bikin",
    "psn": "pesan",
    "pesen": "pesan",
    "krm": "kirim",
    "kalo": "kalau",
    "klo": "kalau",
    "kl": "kalau",
    "brapa": "berapa",
    "brpa": "berapa",
    "piro": "berapa",
    "hrga": "harga",
    "rego": "harga",
    "regane": "harga",
    "mrh": "murah",
    "murmer": "murah",
    "mhl": "mahal",
    "uk": "ukuran",
    "ukrn": "ukuran",
    "redy": "ready",
    "redi": "ready",
    "paking": "pengemasan",
    "peking": "pengemasan",
    "kustem": "custom",
    "watsap": "whatsapp",
    "gede": "besar",
    "gedhe": "besar",
    "dpt": "dapat",
    "dapet": "dapat",
    "ongkirnya": "ongkir",
    "harganya": "harga",
    "hrg": "harga",
    "stoknya": "stok",
    "patungnya": "patung",
    "salibnya": "salib",
    "ukurannya": "ukuran",
    "warnanya": "warna",
    "bahannya": "bahan",
    "katalognya": "katalog",
    "alamatnya": "alamat",
    "lokasinya": "lokasi",
    "kastem": "custom",
    "kustom": "custom",
    "req": "request",
    "merawat": "perawatan",
    "rawat": "perawatan",
    "packing": "pengemasan",
    "kemas": "pengemasan",
    "jogja": "yogyakarta",
    "yogya": "yogyakarta",
}

SUFFIX_STRIP_ROOTS = {
    "patung",
    "salib",
    "stok",
    "stock",
    "harga",
    "hrg",
    "ukuran",
    "bahan",
    "warna",
    "katalog",
    "nota",
    "peti",
    "kayu",
    "kiriman",
    "kirim",
    "pesanan",
    "pesan",
    "pesen",
    "order",
    "beli",
    "bikin",
    "custom",
    "kastem",
    "alamat",
    "lokasi",
    "gudang",
    "bengkel",
    "toko",
    "gambar",
    "foto",
    "ongkir",
    "packing",
    "kemas",
    "murah",
    "mahal",
    "tinggi",
    "berat",
    "isi",
    "admin",
    "kontak",
    "nomor",
    "diskon",
    "garansi",
    "model",
    "jenis",
    "varian",
}


def _strip_enclitic(tok: str) -> str:
    for suf in ("nya", "lah", "kah"):
        if tok.endswith(suf) and len(tok) > len(suf) + 2:
            stem = tok[: -len(suf)]
            if stem in SUFFIX_STRIP_ROOTS or stem in SHORTHAND_MAP:
                return SHORTHAND_MAP.get(stem, stem)
    return tok


TOKEN_CLEAN_RE = re.compile(r"[^a-z0-9\s]")
MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_indonesian_text(text: str) -> str:
    lowered = str(text or "").lower().strip()
    cleaned = TOKEN_CLEAN_RE.sub(" ", lowered)
    out_tokens: List[str] = []
    for raw_tok in cleaned.split():
        if not raw_tok:
            continue
        mapped = SHORTHAND_MAP.get(raw_tok, raw_tok)
        stemmed = _strip_enclitic(mapped)
        out_tokens.append(SHORTHAND_MAP.get(stemmed, stemmed))
    return MULTI_SPACE_RE.sub(" ", " ".join(out_tokens)).strip()


class IndonesianTextNormalizer(BaseEstimator, TransformerMixin):
    """Normalisasi teks dan singkatan percakapan Bahasa Indonesia sehari-hari."""

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        return [normalize_indonesian_text(item) for item in X]
