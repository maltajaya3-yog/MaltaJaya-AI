from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from app.config import RECEIVABLE_FEATURE_COLUMNS


ENGINEERED_FEATURE_COLUMNS: List[str] = [
    *RECEIVABLE_FEATURE_COLUMNS,
    "missing_avg_days_to_pay",
    "balance_to_debit_ratio",
    "days_over_term",
    "payment_gap_to_term_ratio",
]


class ReceivableFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformasi deterministik per baris untuk fitur piutang mitra toko.

    Seluruh perhitungan dilakukan per sampel tanpa menyimpan statistik agregat lintas baris,
    sehingga bebas kebocoran data (data leakage) sebelum tahap imputasi median dan penskalaan.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_out_ = list(ENGINEERED_FEATURE_COLUMNS)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X_df = pd.DataFrame(X, columns=list(RECEIVABLE_FEATURE_COLUMNS))
        else:
            X_df = X.copy()

        for col in RECEIVABLE_FEATURE_COLUMNS:
            if col not in X_df.columns:
                X_df[col] = np.nan
            X_df[col] = pd.to_numeric(X_df[col], errors="coerce")

        debit_safe = X_df["total_debit_6m"].clip(lower=1.0)
        term_safe = X_df["default_term_days"].clip(lower=1.0)

        # Rekalkulasi rasio pembayaran jika kosong namun nilai debit dan kredit tersedia
        reconstructed_ratio = (X_df["total_credit_6m"] / debit_safe).clip(0.0, 1.5)
        X_df["payment_ratio"] = X_df["payment_ratio"].fillna(reconstructed_ratio)

        X_df["missing_avg_days_to_pay"] = X_df["avg_days_to_pay"].isna().astype(float)
        X_df["balance_to_debit_ratio"] = (X_df["current_balance"] / debit_safe).clip(0.0, 5.0)
        X_df["days_over_term"] = X_df["avg_days_to_pay"] - X_df["default_term_days"]
        X_df["payment_gap_to_term_ratio"] = (
            X_df["days_since_last_payment"] / term_safe
        ).clip(0.0, 10.0)

        return X_df[ENGINEERED_FEATURE_COLUMNS]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(ENGINEERED_FEATURE_COLUMNS, dtype=object)


def explain_customer_risk_factors(features: dict, grace_days: int = 7) -> List[str]:
    """Susun maksimal 3 faktor penjelas risiko utama berbahasa Indonesia untuk Owner/Manajer."""
    term = int(features.get("default_term_days") or 60)
    balance = int(features.get("current_balance") or 0)
    debit_6m = int(features.get("total_debit_6m") or 0)
    credit_6m = int(features.get("total_credit_6m") or 0)
    raw_ratio = features.get("payment_ratio")
    pay_ratio = (
        float(raw_ratio)
        if raw_ratio is not None and not pd.isna(raw_ratio)
        else (credit_6m / max(debit_6m, 1))
    )
    avg_days = features.get("avg_days_to_pay")
    open_bon = int(features.get("open_bon_count") or 0)
    last_pay_days = int(features.get("days_since_last_payment") or 0)

    scored_reasons: List[tuple[float, str]] = []

    if avg_days is not None and not pd.isna(avg_days):
        avg_val = float(avg_days)
        overrun = avg_val - term
        if overrun > grace_days:
            scored_reasons.append(
                (
                    overrun / 10.0 + 2.0,
                    f"Rata-rata historis pelunasan ({avg_val:.0f} hari) melampaui batas termin {term} hari",
                )
            )
        elif overrun > 0:
            scored_reasons.append(
                (
                    1.1,
                    f"Rata-rata pelunasan ({avg_val:.0f} hari) mendekati batas toleransi termin {term} hari",
                )
            )
    else:
        scored_reasons.append(
            (
                0.9,
                "Mitra belum memiliki histori nota tempo tertutup sehingga profil pelunasan masih dipantau",
            )
        )

    if pay_ratio < 0.65 and debit_6m > 0:
        scored_reasons.append(
            (
                (0.75 - pay_ratio) * 5.0 + 1.5,
                f"Rasio pembayaran 6 bulan terakhir rendah ({pay_ratio * 100:.1f}% dari total pengambilan)",
            )
        )
    elif pay_ratio < 0.80 and balance > 0:
        scored_reasons.append(
            (
                1.0,
                f"Rasio pelunasan 6 bulan terakhir berada pada level moderat ({pay_ratio * 100:.1f}%)",
            )
        )

    if open_bon >= 3 and balance > 0:
        fmt_bal = f"Rp{balance:,.0f}".replace(",", ".")
        scored_reasons.append(
            (
                open_bon * 0.55 + 1.0,
                f"Terdapat {open_bon} tagihan bon terbuka dengan sisa saldo berjalan {fmt_bal}",
            )
        )
    elif open_bon >= 1 and balance >= 5_000_000:
        fmt_bal = f"Rp{balance:,.0f}".replace(",", ".")
        scored_reasons.append(
            (
                1.2,
                f"Eksposur saldo piutang berjalan cukup besar ({fmt_bal} pada {open_bon} bon aktif)",
            )
        )

    if last_pay_days > int(term * 0.85) and balance > 0:
        scored_reasons.append(
            (
                (last_pay_days / max(term, 1)) + 0.8,
                f"Belum tercatat pembayaran masuk selama {last_pay_days} hari terakhir",
            )
        )

    if not scored_reasons:
        scored_reasons.append(
            (
                1.0,
                f"Pembayaran historis terkendali dalam termin {term} hari dengan rasio lunas {pay_ratio * 100:.1f}%",
            )
        )

    scored_reasons.sort(key=lambda item: item[0], reverse=True)
    return [text for _, text in scored_reasons[:3]]
