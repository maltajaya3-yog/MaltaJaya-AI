from app.config import Settings
from app.ml.predictors import CatalogModelPredictor, ReceivableRiskPredictor


def test_catalog_predictor_detects_ds_audit_typo_and_estimates_missing_price():
    predictor = CatalogModelPredictor()
    assert predictor.load() is True
    assert predictor.is_loaded is True

    # 1. Kasus nyata audit DS (PRD-2207): salah ketik kurang satu nol Rp53.700 vs ~Rp537.000
    typo_res = predictor.analyze_sku(
        nama_barang="SG LENGKUNG 70CM COKLAT",
        kategori="SALIB",
        ukuran_cm=70.0,
        input_price_idr=53700,
    )
    assert typo_res["predicted_sub_category"] == "SALIB DINDING/GANTUNG KAYU"
    assert typo_res["price_anomaly_detected"] is True
    assert typo_res["audit_status"] == "underpriced_typo_risk"
    assert typo_res["estimated_fair_price_idr"] >= 280000

    # 2. Harga benar (Rp537.000) pada produk yang sama
    fair_res = predictor.analyze_sku(
        nama_barang="SG LENGKUNG 70CM COKLAT",
        kategori="SALIB",
        ukuran_cm=70.0,
        input_price_idr=537000,
    )
    assert fair_res["price_anomaly_detected"] is False
    assert fair_res["audit_status"] == "fair_price"

    # 3. Kasus nyata audit DS (PRD-0565): harga dan ukuran kosong pada Patung Maria Batik Tulis
    missing_res = predictor.analyze_sku(
        nama_barang="PT MARIA BUNDA JAWA BATIK TULIS",
        kategori="PATUNG",
    )
    assert missing_res["predicted_sub_category"] == "PATUNG MARIA"
    assert missing_res["price_anomaly_detected"] is False
    assert missing_res["audit_status"] == "estimated_only"
    assert missing_res["estimated_fair_price_idr"] >= 40000


def test_receivable_risk_predictor_high_low_and_missing_history():
    predictor = ReceivableRiskPredictor()
    assert predictor.load() is True
    assert predictor.active_model_name == "random_forest_v1"
    cfg = Settings(GRACE_DAYS=7, RISK_THRESHOLD_MEDIUM=0.40, RISK_THRESHOLD_HIGH=0.65)

    high = predictor.predict_features(
        customer_ref="CUST-ANON-01",
        features={
            "default_term_days": 60,
            "current_balance": 9800000,
            "total_debit_6m": 18500000,
            "total_credit_6m": 8700000,
            "payment_ratio": 0.4703,
            "avg_days_to_pay": 89.0,
            "open_bon_count": 4,
            "days_since_last_payment": 62,
        },
        settings=cfg,
    )
    assert high["risk_label"] == "tinggi"
    assert high["predicted_late"] is True
    assert high["risk_score"] >= 0.65
    assert len(high["top_factors"]) >= 1

    new_partner = predictor.predict_features(
        customer_ref="CUST-ANON-02",
        features={
            "default_term_days": 60,
            "current_balance": 1200000,
            "total_debit_6m": 12000000,
            "total_credit_6m": 10800000,
            "payment_ratio": None,
            "avg_days_to_pay": None,
            "open_bon_count": 1,
            "days_since_last_payment": 10,
        },
        settings=cfg,
    )
    assert new_partner["risk_label"] == "rendah"
    assert new_partner["predicted_late"] is False
