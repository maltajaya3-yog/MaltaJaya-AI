import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import DATA_DIR, RECEIVABLE_FEATURE_COLUMNS, get_settings


def build_synthetic_receivables(
    n_samples: int = 240,
    grace_days: int = 7,
    seed: int = 42,
) -> pd.DataFrame:
    """Bangkitkan dataset piutang toko sintetis terkalibrasi domain UMKM Maltajaya.

    Distribusi mengikuti pola penjualan tempo B2B kerajinan patung dan salib ke ~200+ mitra toko:
    - Termin standar 30, 45, 60, atau 90 hari.
    - Sebagian kecil mitra baru (~5%) belum memiliki histori nota lunas (avg_days_to_pay bernilai NaN)
      sehingga pipeline preprocessing wajib menangani imputasi secara eksplisit.
    - Target biner `is_late` merepresentasikan risiko keterlambatan pelunasan melewati
      (default_term_days + grace_days) dengan proporsi kelas tidak seimbang (~28-32% terlambat).
    """
    rng = np.random.default_rng(seed)

    segments = rng.choice(
        ["disiplin", "musiman_padat", "arus_kas_ketat"],
        size=n_samples,
        p=[0.56, 0.26, 0.18],
    )

    term_options = np.array([30, 45, 60, 90])
    default_term_days = rng.choice(
        term_options, size=n_samples, p=[0.22, 0.18, 0.45, 0.15]
    )

    rows = []
    for idx in range(n_samples):
        seg = segments[idx]
        term = int(default_term_days[idx])

        if seg == "disiplin":
            debit_6m = int(rng.integers(4_500, 38_000) * 1_000)
            pay_ratio = float(np.clip(rng.normal(0.91, 0.07), 0.68, 1.0))
            open_bon = int(rng.choice([0, 1, 2, 3], p=[0.35, 0.42, 0.18, 0.05]))
            delay_offset = rng.normal(-5.0, 7.5)
            last_pay_gap = int(np.clip(rng.normal(term * 0.35, 9.0), 2, 65))
        elif seg == "musiman_padat":
            debit_6m = int(rng.integers(8_000, 52_000) * 1_000)
            pay_ratio = float(np.clip(rng.normal(0.74, 0.11), 0.42, 0.96))
            open_bon = int(rng.choice([1, 2, 3, 4, 5], p=[0.18, 0.34, 0.28, 0.14, 0.06]))
            delay_offset = rng.normal(grace_days - 1.0, 10.5)
            last_pay_gap = int(np.clip(rng.normal(term * 0.68, 14.0), 5, 110))
        else:
            debit_6m = int(rng.integers(6_000, 46_000) * 1_000)
            pay_ratio = float(np.clip(rng.normal(0.51, 0.14), 0.15, 0.82))
            open_bon = int(rng.choice([2, 3, 4, 5, 6], p=[0.15, 0.30, 0.28, 0.17, 0.10]))
            delay_offset = rng.normal(grace_days + 14.0, 12.0)
            last_pay_gap = int(np.clip(rng.normal(term * 1.05, 18.0), 14, 150))

        credit_6m = int(round((debit_6m * pay_ratio) / 1_000.0) * 1_000)
        credit_6m = min(credit_6m, debit_6m)

        residual_6m = max(0, debit_6m - credit_6m)
        if open_bon == 0:
            current_balance = 0
            actual_pay_ratio = 1.0
            credit_6m = debit_6m
        else:
            carryover = int(rng.integers(0, 2_500) * 1_000) if seg != "disiplin" else 0
            current_balance = max(350_000, residual_6m + carryover)
            actual_pay_ratio = round(credit_6m / debit_6m, 4) if debit_6m > 0 else 0.0

        avg_days = round(float(np.clip(term + delay_offset, 12.0, 165.0)), 1)

        # Hitung kecenderungan risiko aktual berbasis kombinasi perilaku historis dan beban saldo berjalan
        effective_overrun = avg_days - (term + grace_days)
        balance_pressure = current_balance / max(debit_6m, 1)
        bon_interaction = 0.42 if (open_bon >= 3 and actual_pay_ratio < 0.68) else 0.0
        stagnation_penalty = 0.38 if last_pay_gap > (term * 0.85) else 0.0

        logit = (
            -1.35
            + 0.115 * effective_overrun
            + 2.10 * max(0.0, 0.75 - actual_pay_ratio)
            + 1.35 * max(0.0, balance_pressure - 0.30)
            + 0.18 * max(0, open_bon - 2)
            + bon_interaction
            + stagnation_penalty
            + rng.normal(0.0, 0.55)
        )
        prob_late = 1.0 / (1.0 + np.exp(-logit))
        is_late = int(prob_late >= 0.52)

        rows.append(
            {
                "customer_ref": f"CUST-ANON-{idx + 1:03d}",
                "is_synthetic_data": True,
                "default_term_days": term,
                "current_balance": int(current_balance),
                "total_debit_6m": int(debit_6m),
                "total_credit_6m": int(credit_6m),
                "payment_ratio": actual_pay_ratio,
                "avg_days_to_pay": avg_days,
                "open_bon_count": int(open_bon),
                "days_since_last_payment": int(last_pay_gap),
                "is_late": is_late,
            }
        )

    df = pd.DataFrame(rows)

    # Simulasikan kondisi riil: ~5% mitra baru belum punya histori pelunasan nota tertutup,
    # dan ~3% baris dari rekap Excel lama belum memiliki rasio terhitung.
    missing_avg_idx = rng.choice(df.index, size=max(1, int(0.05 * n_samples)), replace=False)
    df.loc[missing_avg_idx, "avg_days_to_pay"] = np.nan

    missing_ratio_idx = rng.choice(
        df.index.difference(missing_avg_idx),
        size=max(1, int(0.03 * n_samples)),
        replace=False,
    )
    df.loc[missing_ratio_idx, "payment_ratio"] = np.nan

    ordered_cols = ["customer_ref", "is_synthetic_data", *RECEIVABLE_FEATURE_COLUMNS, "is_late"]
    return df[ordered_cols]


def write_ds_contract_template(target_path: Path) -> None:
    """Tulis contoh skema CSV kontrak fitur untuk sinkronisasi dengan tim Data Science (T04)."""
    sample = pd.DataFrame(
        [
            {
                "customer_ref": "CUST-ANON-001",
                "is_synthetic_data": False,
                "default_term_days": 60,
                "current_balance": 2470000,
                "total_debit_6m": 11200000,
                "total_credit_6m": 8730000,
                "payment_ratio": 0.7795,
                "avg_days_to_pay": 66.0,
                "open_bon_count": 2,
                "days_since_last_payment": 15,
                "is_late": 0,
            },
            {
                "customer_ref": "CUST-ANON-002",
                "is_synthetic_data": False,
                "default_term_days": 60,
                "current_balance": 8450000,
                "total_debit_6m": 16500000,
                "total_credit_6m": 8050000,
                "payment_ratio": 0.4879,
                "avg_days_to_pay": 84.5,
                "open_bon_count": 4,
                "days_since_last_payment": 58,
                "is_late": 1,
            },
        ]
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(target_path, index=False)


def write_ds_catalog_contract_template(target_path: Path) -> None:
    """Tulis contoh skema CSV 17 kolom MASTER_PRODUK_ML_READY hasil wrangling DS (T04)."""
    sample = pd.DataFrame(
        [
            {
                "product_uid": "PRD-SYN-0001",
                "kategori": "PATUNG",
                "sub_kategori_clean": "PATUNG MARIA TANGAN TERBUKA",
                "nama_barang": "PT MARIA TANGAN TERBUKA 30CM KLASIK SINTETIS",
                "ukuran_cm_clean": 30.0,
                "is_ukuran_missing": 0,
                "ukuran_source": "ORIGINAL",
                "bahan_kayu": "NON_KAYU_RESIN",
                "finishing_warna": "KLASIK",
                "is_set_paket": 0,
                "is_kristen_tanpa_korpus": 0,
                "is_batik": 0,
                "is_dinding": 0,
                "is_duduk_meja": 0,
                "panjang_nama_kata": 7,
                "harga_jual": 175000,
                "log1p_harga_jual": round(float(np.log1p(175000)), 6),
            },
            {
                "product_uid": "PRD-SYN-0002",
                "kategori": "SALIB",
                "sub_kategori_clean": "SALIB DINDING/GANTUNG KAYU",
                "nama_barang": "SG KAYU JATI 40CM COKLAT SINTETIS",
                "ukuran_cm_clean": 40.0,
                "is_ukuran_missing": 0,
                "ukuran_source": "ORIGINAL",
                "bahan_kayu": "KAYU_JATI",
                "finishing_warna": "COKLAT",
                "is_set_paket": 0,
                "is_kristen_tanpa_korpus": 0,
                "is_batik": 0,
                "is_dinding": 1,
                "is_duduk_meja": 0,
                "panjang_nama_kata": 6,
                "harga_jual": 160000,
                "log1p_harga_jual": round(float(np.log1p(160000)), 6),
            },
        ]
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(target_path, index=False)


def build_synthetic_catalog(seed: int = 42) -> pd.DataFrame:
    """Bangkitkan cermin sintetis 17 kolom skema MASTER_PRODUK_ML_READY untuk pengujian CI publik."""
    rng = np.random.default_rng(seed)
    specs = [
        ("PATUNG", "PATUNG JESUS", "PT HATI KUDUS YESUS", "NON_KAYU_RESIN", 220000, 24),
        ("PATUNG", "PATUNG KELUARGA KUDUS", "PT KELUARGA KUDUS", "NON_KAYU_RESIN", 190000, 26),
        ("PATUNG", "PATUNG MARIA", "PT BUNDA MARIA FATIMA", "NON_KAYU_RESIN", 180000, 26),
        ("PATUNG", "PATUNG MARIA LOURDES", "PT MARIA LOURDES", "NON_KAYU_RESIN", 185000, 18),
        ("PATUNG", "PATUNG MARIA TANGAN TERBUKA", "PT MARIA TANGAN TERBUKA", "NON_KAYU_RESIN", 195000, 20),
        ("PATUNG", "PATUNG PIETA", "PT PIETA", "NON_KAYU_RESIN", 310000, 12),
        ("PATUNG", "PATUNG SANTO DAN SANTA", "PT SANTO YOSEF ANTONIUS", "NON_KAYU_RESIN", 210000, 22),
        ("PATUNG", "PERJAMUAN", "RELIEF PERJAMUAN KUDUS", "NON_KAYU_RESIN", 205000, 12),
        ("PATUNG", "PERLENGKAPAN NATAL", "SET NATAL KANDANG MALAIKAT", "NON_KAYU_RESIN", 420000, 20),
        ("PATUNG", "TEMPAT LILIN", "TEMPAT LILIN DOA", "NON_KAYU_RESIN", 42000, 16),
        ("SALIB", "SALIB DINDING/GANTUNG BENEDICT'S", "SG BENEDICT KORPUS", "KAYU_JATI", 95000, 18),
        ("SALIB", "SALIB DINDING/GANTUNG BENEDICT'S MEDALI KAYU", "SG BENEDICT MEDALI KAYU", "KAYU_JATI", 165000, 16),
        ("SALIB", "SALIB DINDING/GANTUNG KAYU", "SG KAYU KORPUS", "KAYU_SONO", 115000, 36),
        ("SALIB", "SALIB DINDING/GANTUNG MOTIF MALTA", "SG MOTIF MALTA UKIR", "KAYU_JATI", 110000, 12),
        ("SALIB", "SALIB MEJA/DUDUK BENEDICT'S", "SD MEJA BENEDICT", "KAYU_SONO", 82000, 14),
        ("SALIB", "SALIB MEJA/DUDUK BENEDICT'S MEDALI KAYU", "SD MEJA BENEDICT MEDALI KAYU", "KAYU_JATI", 145000, 16),
        ("SALIB", "SALIB MEJA/DUDUK KAYU", "SD DUDUK KAYU", "KAYU_HITAM", 88000, 28),
        ("SALIB", "SALIB MEJA/DUDUK MOTIF MALTA", "SD DUDUK MOTIF MALTA", "KAYU_JATI", 118000, 12),
    ]
    finishes = ["KLASIK", "WARNA", "PUTIH", "COKLAT", "IVORY", "GOLD", "SILVER", "TEMBAGA", "BIRU", "MUTIARA", "BATIK_TULIS"]
    sizes = [12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0]

    rows = []
    uid_counter = 1
    for kat, sub_kat, prefix, default_wood, base_price, count in specs:
        for i in range(count):
            finish = finishes[(uid_counter + i) % len(finishes)]
            size = float(rng.choice(sizes))
            is_missing = int(sub_kat in ("TEMPAT LILIN", "PERJAMUAN") and (i % 3 == 0))
            size_clean = np.nan if is_missing else size
            is_set = int("SET" in prefix or (sub_kat == "PERLENGKAPAN NATAL" and i % 2 == 0))
            is_batik = int(finish == "BATIK_TULIS")
            is_dinding = int("DINDING" in sub_kat)
            is_duduk = int("MEJA/DUDUK" in sub_kat)
            is_kristen = int(kat == "SALIB" and (i % 5 == 0))
            wood = default_wood if kat == "SALIB" else "NON_KAYU_RESIN"

            size_txt = "" if is_missing else f"{int(size)}CM "
            extra_tag = "KRISTEN " if is_kristen else ("SET " if is_set else "")
            nama = f"{prefix} {extra_tag}{size_txt}{finish} SINTETIS V{uid_counter}".strip()
            word_count = len(nama.split())

            eff_size = 15.0 if is_missing else size
            mult = (eff_size / 30.0) ** 1.45
            if is_set:
                mult *= 2.4
            if is_batik:
                mult *= 1.35
            if is_kristen:
                mult *= 0.82
            noisy_price = max(15000, int(round((base_price * mult * rng.uniform(0.90, 1.12)) / 500.0) * 500))

            rows.append(
                {
                    "product_uid": f"SYN-{uid_counter:04d}",
                    "kategori": kat,
                    "sub_kategori_clean": sub_kat,
                    "nama_barang": nama,
                    "ukuran_cm_clean": size_clean,
                    "is_ukuran_missing": is_missing,
                    "ukuran_source": "MISSING" if is_missing else "ORIGINAL",
                    "bahan_kayu": wood,
                    "finishing_warna": finish,
                    "is_set_paket": is_set,
                    "is_kristen_tanpa_korpus": is_kristen,
                    "is_batik": is_batik,
                    "is_dinding": is_dinding,
                    "is_duduk_meja": is_duduk,
                    "panjang_nama_kata": word_count,
                    "harga_jual": noisy_price,
                    "log1p_harga_jual": round(float(np.log1p(noisy_price)), 6),
                }
            )
            uid_counter += 1

    return pd.DataFrame(rows)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Bangkitkan dataset sintetis berlabel untuk pemodelan risiko piutang dan katalog Maltajaya."
    )
    parser.add_argument("--samples", type=int, default=240, help="Jumlah baris mitra toko.")
    parser.add_argument(
        "--grace-days",
        type=int,
        default=settings.grace_days,
        help="Toleransi hari di atas default_term_days untuk acuan keterlambatan.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed generator acak.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "synthetic" / "receivables_synthetic.csv",
        help="Lokasi file CSV output piutang sintetis.",
    )
    args = parser.parse_args()

    df = build_synthetic_receivables(
        n_samples=args.samples,
        grace_days=args.grace_days,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    template_path = DATA_DIR / "processed" / "ds_feature_contract_template.csv"
    write_ds_contract_template(template_path)

    catalog_syn_path = DATA_DIR / "synthetic" / "catalog_ml_synthetic.csv"
    catalog_df = build_synthetic_catalog(seed=args.seed)
    catalog_df.to_csv(catalog_syn_path, index=False)

    catalog_template_path = DATA_DIR / "processed" / "ds_catalog_contract_template.csv"
    write_ds_catalog_contract_template(catalog_template_path)

    late_count = int(df["is_late"].sum())
    late_pct = (late_count / len(df)) * 100
    print(f"Saved synthetic receivables dataset: {args.output} ({len(df)} rows)")
    print(f"Class distribution -> on_time (0): {len(df) - late_count}, late (1): {late_count} ({late_pct:.1f}%)")
    print(f"Missing values -> avg_days_to_pay: {int(df['avg_days_to_pay'].isna().sum())}, payment_ratio: {int(df['payment_ratio'].isna().sum())}")
    print(f"Saved synthetic catalog dataset: {catalog_syn_path} ({len(catalog_df)} rows, {catalog_df['sub_kategori_clean'].nunique()} sub-categories)")
    print(f"Saved DS contract templates: {template_path}, {catalog_template_path}")


if __name__ == "__main__":
    main()
