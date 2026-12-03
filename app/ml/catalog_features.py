import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from app.config import CATALOG_BINARY_NUMERIC_COLUMNS, CATALOG_CATEGORICAL_COLUMNS

SIZE_CM_REGEX = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*CM\b", re.IGNORECASE)
SUBCATEGORY_COLOR_PAREN_REGEX = re.compile(r"\s*\([^)]*\)\s*")


def clean_sub_category_label(raw_label: Optional[str]) -> Optional[str]:
    """Standarisasi penulisan sub_kategori mentah agar selaras dengan 18 kelas DS."""
    if raw_label is None or (isinstance(raw_label, float) and np.isnan(raw_label)):
        return None
    txt = str(raw_label).strip().upper()
    if not txt:
        return None
    txt = SUBCATEGORY_COLOR_PAREN_REGEX.sub(" ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    replacements = {
        "SALIB DINDING BENEDICT'S MEDALI KAYU": "SALIB DINDING/GANTUNG BENEDICT'S MEDALI KAYU",
        "SALIB DINDING BENEDICT'S": "SALIB DINDING/GANTUNG BENEDICT'S",
        "SALIB DINDING KAYU": "SALIB DINDING/GANTUNG KAYU",
        "SALIB DINDING MOTIF MALTA": "SALIB DINDING/GANTUNG MOTIF MALTA",
        "SALIB DUDUK/MEJA KAYU": "SALIB MEJA/DUDUK KAYU",
        "SALIB DUDUK/MEJA BENEDICT'S": "SALIB MEJA/DUDUK BENEDICT'S",
        "SALIB DUDUK/MEJA BENEDICT'S MEDALI KAYU": "SALIB MEJA/DUDUK BENEDICT'S MEDALI KAYU",
        "SALIB DUDUK/MEJA MOTIF MALTA": "SALIB MEJA/DUDUK MOTIF MALTA",
    }
    return replacements.get(txt, txt)


def infer_wood_material(nama_upper: str, kategori_upper: str, sub_upper: str = "") -> str:
    combined = f"{nama_upper} {sub_upper}".strip()
    if "JATI" in combined:
        return "KAYU_JATI"
    if "SONO" in combined:
        return "KAYU_SONO"
    if "KAYU HITAM" in combined or "EBONI" in combined or "HITAM" in combined and "KAYU" in combined:
        return "KAYU_HITAM"
    if "KAYU" in combined or kategori_upper == "SALIB":
        return "KAYU_LAIN" if "KAYU" in combined else "NON_KAYU_RESIN"
    return "NON_KAYU_RESIN"


def infer_finishing_color(nama_upper: str) -> str:
    if "BATIK TULIS" in nama_upper:
        return "BATIK_TULIS"
    if "BATIK KAIN" in nama_upper:
        return "BATIK_KAIN"
    if "BATIK" in nama_upper:
        return "BATIK_LAIN"
    for token in (
        "KLASIK",
        "GOLD",
        "SILVER",
        "TEMBAGA",
        "IVORY",
        "MUTIARA",
        "PUTIH",
        "BIRU",
        "COKLAT",
        "WARNA",
    ):
        if re.search(rf"\b{token}\b", nama_upper):
            return token
    return "LAINNYA"


def normalize_catalog_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Pastikan seluruh kolom fitur deterministik tersedia dan membuang kolom ID/audit/target harga.

    Seluruh transformasi di fungsi ini murni per baris (row-wise) tanpa statistik agregat lintas sampel,
    sehingga aman dari kebocoran data baik pada pelatihan maupun inferensi satu baris di REST API.
    """
    out = pd.DataFrame(index=df.index)

    nama_series = df.get("nama_barang", pd.Series("", index=df.index)).fillna("").astype(str)
    out["nama_barang"] = (
        nama_series.str.upper().str.replace(r"\s+", " ", regex=True).str.strip()
    )

    if "kategori" in df.columns:
        kat_raw = df["kategori"].fillna("").astype(str).str.upper().str.strip()
    else:
        kat_raw = pd.Series("", index=df.index)
    inferred_kat = np.where(
        out["nama_barang"].str.startswith(("SG ", "SD ", "SALIB ")),
        "SALIB",
        "PATUNG",
    )
    out["kategori"] = np.where(kat_raw.isin(["PATUNG", "SALIB"]), kat_raw, inferred_kat)

    raw_sub = df["sub_kategori_clean"] if "sub_kategori_clean" in df.columns else df.get("sub_kategori")
    if raw_sub is not None:
        out["sub_kategori_clean"] = [clean_sub_category_label(v) or "UNKNOWN" for v in raw_sub]
    else:
        out["sub_kategori_clean"] = "UNKNOWN"

    raw_size_col = "ukuran_cm_clean" if "ukuran_cm_clean" in df.columns else "ukuran_cm"
    if raw_size_col in df.columns:
        parsed_size = pd.to_numeric(df[raw_size_col], errors="coerce")
    else:
        parsed_size = pd.Series(np.nan, index=df.index, dtype=float)

    # Pulihkan ukuran dari nama_barang hanya jika kolom ukuran belum terisi namun tertulis eksplisit (mis. '30CM')
    extracted_sizes: List[float] = []
    for val, name_txt in zip(parsed_size, out["nama_barang"]):
        if pd.notna(val) and float(val) > 0:
            extracted_sizes.append(float(val))
        else:
            match = SIZE_CM_REGEX.search(name_txt)
            if match:
                extracted_sizes.append(float(match.group(1).replace(",", ".")))
            else:
                extracted_sizes.append(np.nan)
    out["ukuran_cm_clean"] = pd.Series(extracted_sizes, index=df.index, dtype=float)

    if "is_ukuran_missing" in df.columns:
        out["is_ukuran_missing"] = (
            pd.to_numeric(df["is_ukuran_missing"], errors="coerce")
            .fillna(out["ukuran_cm_clean"].isna().astype(int))
            .astype(int)
        )
    else:
        out["is_ukuran_missing"] = out["ukuran_cm_clean"].isna().astype(int)

    if "bahan_kayu" in df.columns:
        out["bahan_kayu"] = df["bahan_kayu"].fillna("NON_KAYU_RESIN").astype(str).str.upper().str.strip()
    else:
        out["bahan_kayu"] = [
            infer_wood_material(n, k, s)
            for n, k, s in zip(out["nama_barang"], out["kategori"], out["sub_kategori_clean"])
        ]

    if "finishing_warna" in df.columns:
        out["finishing_warna"] = df["finishing_warna"].fillna("LAINNYA").astype(str).str.upper().str.strip()
    else:
        out["finishing_warna"] = [infer_finishing_color(n) for n in out["nama_barang"]]

    def _bin_col(col_name: str, pattern: str) -> pd.Series:
        if col_name in df.columns:
            return pd.to_numeric(df[col_name], errors="coerce").fillna(0).astype(int)
        return out["nama_barang"].str.contains(pattern, regex=True, na=False).astype(int)

    out["is_set_paket"] = _bin_col("is_set_paket", r"\b(?:SET|PAKET|JALAN SALIB|PERJAMUAN)\b")
    out["is_kristen_tanpa_korpus"] = _bin_col("is_kristen_tanpa_korpus", r"\b(?:KRISTEN|TANPA KORPUS|POLOS)\b")
    out["is_batik"] = _bin_col("is_batik", r"\bBATIK\b")
    out["is_dinding"] = (
        pd.to_numeric(df["is_dinding"], errors="coerce").fillna(0).astype(int)
        if "is_dinding" in df.columns
        else (
            out["nama_barang"].str.contains(r"\b(?:SG|GANTUNG|DINDING)\b", regex=True, na=False)
            | out["sub_kategori_clean"].str.contains("DINDING", na=False)
        ).astype(int)
    )
    out["is_duduk_meja"] = (
        pd.to_numeric(df["is_duduk_meja"], errors="coerce").fillna(0).astype(int)
        if "is_duduk_meja" in df.columns
        else (
            out["nama_barang"].str.contains(r"\b(?:SD|DUDUK|MEJA)\b", regex=True, na=False)
            | out["sub_kategori_clean"].str.contains("MEJA/DUDUK", na=False)
        ).astype(int)
    )

    if "panjang_nama_kata" in df.columns:
        out["panjang_nama_kata"] = pd.to_numeric(df["panjang_nama_kata"], errors="coerce").fillna(1).astype(int)
    else:
        out["panjang_nama_kata"] = out["nama_barang"].str.split().str.len().clip(lower=1).astype(int)

    return out


class HierarchicalCatalogPreprocessor(BaseEstimator, TransformerMixin):
    """Imputasi median ukuran berbasis kelompok pada data latih tanpa kebocoran data.

    - Untuk klasifikasi `sub_kategori_clean` (`include_sub_category=False`):
      median `ukuran_cm_clean` dihitung per `kategori` (`PATUNG`/`SALIB`) hanya dari `X_train`
      agar label target `sub_kategori_clean` tidak bocor ke fitur uji.
    - Untuk regresi `log1p_harga_jual` (`include_sub_category=True`):
      median `ukuran_cm_clean` dihitung per `sub_kategori_clean` pada `X_train` dengan fallback
      ke median `kategori` lalu median global `X_train`, sesuai kamus data DS (`T04`).
    """

    def __init__(self, include_sub_category: bool = False):
        self.include_sub_category = include_sub_category

    def fit(self, X: pd.DataFrame, y=None):
        norm = normalize_catalog_dataframe(X)
        valid_sizes = norm["ukuran_cm_clean"].dropna()
        self.global_median_ = float(valid_sizes.median()) if len(valid_sizes) > 0 else 30.0

        self.kategori_medians_: Dict[str, float] = (
            norm.groupby("kategori")["ukuran_cm_clean"].median().dropna().to_dict()
        )
        if self.include_sub_category:
            self.sub_kategori_medians_: Dict[str, float] = (
                norm.groupby("sub_kategori_clean")["ukuran_cm_clean"].median().dropna().to_dict()
            )
        else:
            self.sub_kategori_medians_ = {}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        norm = normalize_catalog_dataframe(X)
        imputed_sizes: List[float] = []
        for size_val, kat, sub_kat in zip(
            norm["ukuran_cm_clean"], norm["kategori"], norm["sub_kategori_clean"]
        ):
            if pd.notna(size_val) and float(size_val) > 0:
                imputed_sizes.append(float(size_val))
            elif self.include_sub_category and sub_kat in self.sub_kategori_medians_:
                imputed_sizes.append(float(self.sub_kategori_medians_[sub_kat]))
            elif kat in self.kategori_medians_:
                imputed_sizes.append(float(self.kategori_medians_[kat]))
            else:
                imputed_sizes.append(self.global_median_)

        norm["ukuran_cm_imputed"] = pd.Series(imputed_sizes, index=norm.index, dtype=float)
        norm["log1p_ukuran_cm"] = np.log1p(norm["ukuran_cm_imputed"].clip(lower=0.0))

        selected_cols = [
            "nama_barang",
            *CATALOG_CATEGORICAL_COLUMNS,
            *(["sub_kategori_clean"] if self.include_sub_category else []),
            "ukuran_cm_imputed",
            "log1p_ukuran_cm",
            *CATALOG_BINARY_NUMERIC_COLUMNS,
        ]
        return norm[selected_cols]
