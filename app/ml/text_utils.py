import re
from typing import Iterable, List

from sklearn.base import BaseEstimator, TransformerMixin

SHORTHAND_MAP = {
    "sdh": "sudah",
    "udah": "sudah",
    "blm": "belum",
    "blom": "belum",
    "tdk": "tidak",
    "tak": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "trf": "transfer",
    "tf": "transfer",
    "dpn": "depan",
    "mgg": "minggu",
    "bln": "bulan",
    "tgl": "tanggal",
    "lg": "lagi",
    "krn": "karena",
    "utk": "untuk",
    "yg": "yang",
    "dgn": "dengan",
    "brg": "barang",
    "byr": "bayar",
    "hub": "hubungi",
    "wa": "whatsapp",
    "nomer": "nomor",
    "tlp": "telepon",
    "telp": "telepon",
}

TOKEN_CLEAN_RE = re.compile(r"[^a-z0-9\s]")
MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_indonesian_text(text: str) -> str:
    lowered = str(text or "").lower().strip()
    cleaned = TOKEN_CLEAN_RE.sub(" ", lowered)
    tokens = [SHORTHAND_MAP.get(tok, tok) for tok in cleaned.split() if tok]
    return MULTI_SPACE_RE.sub(" ", " ".join(tokens)).strip()


class IndonesianTextNormalizer(BaseEstimator, TransformerMixin):
    """Normalisasi teks dan singkatan operasional staf berbahasa Indonesia."""

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        return [normalize_indonesian_text(item) for item in X]
