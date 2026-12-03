from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from app.config import ARTIFACTS_DIR, RECEIVABLE_FEATURE_COLUMNS, Settings, get_settings
from app.ml.catalog_features import clean_sub_category_label
from app.ml.features import explain_customer_risk_factors


def _fmt_rupiah(value: int) -> str:
    return f"Rp{value:,.0f}".replace(",", ".")


def _round_catalog_price(value: float) -> int:
    return max(500, int(round(value / 500.0) * 500))


class ReceivableRiskPredictor:
    """Antarmuka inferensi Python murni untuk model klasifikasi risiko piutang (T12 -> siap diimpor T13)."""

    def __init__(self, artifact_path: Path = ARTIFACTS_DIR / "risk_model.joblib") -> None:
        self.artifact_path = artifact_path
        self._bundle: Optional[dict] = None

    def load(self) -> bool:
        if not self.artifact_path.exists():
            self._bundle = None
            return False
        self._bundle = joblib.load(self.artifact_path)
        return True

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    @property
    def active_model_name(self) -> str:
        if not self._bundle:
            return "unloaded"
        return str(self._bundle.get("model_name", "random_forest_v1"))

    @property
    def model_version(self) -> str:
        if not self._bundle:
            return "0.0.0"
        return str(self._bundle.get("model_version", "1.0.0"))

    def predict_features(
        self,
        features: Dict[str, Any],
        customer_ref: str = "CUST-ANON-001",
        settings: Optional[Settings] = None,
    ) -> Dict[str, Any]:
        cfg = settings or get_settings()
        if not self._bundle and not self.load():
            raise RuntimeError("Artefak model risiko piutang belum tersedia.")

        assert self._bundle is not None
        pipeline = self._bundle["pipeline"]
        row_df = pd.DataFrame([{col: features.get(col) for col in RECEIVABLE_FEATURE_COLUMNS}])

        prob_late = float(pipeline.predict_proba(row_df)[0, 1])
        risk_score = round(min(max(prob_late, 0.0), 1.0), 4)

        if risk_score >= cfg.risk_threshold_high:
            risk_label = "tinggi"
        elif risk_score >= cfg.risk_threshold_medium:
            risk_label = "sedang"
        else:
            risk_label = "rendah"

        return {
            "customer_ref": customer_ref,
            "model_name": self.active_model_name,
            "model_version": self.model_version,
            "risk_score": risk_score,
            "risk_label": risk_label,
            "predicted_late": bool(risk_score >= 0.50),
            "top_factors": explain_customer_risk_factors(features, grace_days=cfg.grace_days),
        }


class CatalogModelPredictor:
    """Antarmuka inferensi Python murni untuk model sub-kategori & audit harga katalog DS (T04 -> T12)."""

    def __init__(
        self,
        clf_path: Optional[Path] = None,
        reg_path: Optional[Path] = None,
    ) -> None:
        self.clf_path = clf_path or (ARTIFACTS_DIR / "catalog_subcategory_model.joblib")
        self.reg_path = reg_path or (ARTIFACTS_DIR / "catalog_price_model.joblib")
        self._clf_pipeline = None
        self._reg_pipeline = None
        self.classification_model_name: str = "unloaded"
        self.pricing_model_name: str = "unloaded"
        self.known_sub_categories: set[str] = set()
        self.anomaly_log_threshold: float = 0.72

    @property
    def is_loaded(self) -> bool:
        return self._clf_pipeline is not None and self._reg_pipeline is not None

    def load(self) -> bool:
        if not self.clf_path.exists() or not self.reg_path.exists():
            self._clf_pipeline = None
            self._reg_pipeline = None
            return False

        clf_bundle = joblib.load(self.clf_path)
        reg_bundle = joblib.load(self.reg_path)
        self._clf_pipeline = clf_bundle["pipeline"]
        self._reg_pipeline = reg_bundle["pipeline"]
        self.classification_model_name = str(clf_bundle.get("model_name", "catalog_clf_v1"))
        self.pricing_model_name = str(reg_bundle.get("model_name", "catalog_reg_v1"))
        self.known_sub_categories = set(clf_bundle.get("classes", []))
        self.anomaly_log_threshold = float(reg_bundle.get("anomaly_log_threshold", 0.72))
        return True

    def analyze_sku(
        self,
        nama_barang: str,
        kategori: Optional[str] = None,
        sub_kategori: Optional[str] = None,
        ukuran_cm: Optional[float] = None,
        bahan_kayu: Optional[str] = None,
        finishing_warna: Optional[str] = None,
        is_set_paket: Optional[bool] = None,
        is_kristen_tanpa_korpus: Optional[bool] = None,
        is_batik: Optional[bool] = None,
        input_price_idr: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not self.is_loaded and not self.load():
            raise RuntimeError("Artefak model katalog DS belum tersedia.")

        record: Dict[str, Any] = {"nama_barang": nama_barang}
        if kategori is not None:
            record["kategori"] = kategori
        if ukuran_cm is not None:
            record["ukuran_cm_clean"] = ukuran_cm
            record["is_ukuran_missing"] = 0
        if bahan_kayu is not None:
            record["bahan_kayu"] = bahan_kayu
        if finishing_warna is not None:
            record["finishing_warna"] = finishing_warna
        if is_set_paket is not None:
            record["is_set_paket"] = int(is_set_paket)
        if is_kristen_tanpa_korpus is not None:
            record["is_kristen_tanpa_korpus"] = int(is_kristen_tanpa_korpus)
        if is_batik is not None:
            record["is_batik"] = int(is_batik)

        df_single = pd.DataFrame([record])
        pred_sub = str(self._clf_pipeline.predict(df_single)[0])
        probs = self._clf_pipeline.predict_proba(df_single)[0]
        confidence = round(float(np.max(probs)), 4)

        cleaned_user_sub = clean_sub_category_label(sub_kategori)
        pricing_sub = (
            cleaned_user_sub
            if (cleaned_user_sub and cleaned_user_sub in self.known_sub_categories)
            else pred_sub
        )

        df_reg = df_single.copy()
        df_reg["sub_kategori_clean"] = pricing_sub
        pred_log_price = float(self._reg_pipeline.predict(df_reg)[0])

        est_rp = _round_catalog_price(float(np.expm1(pred_log_price)))
        low_rp = _round_catalog_price(float(np.expm1(pred_log_price - self.anomaly_log_threshold)))
        high_rp = _round_catalog_price(float(np.expm1(pred_log_price + self.anomaly_log_threshold)))

        notes: List[str] = []
        if input_price_idr is None:
            notes.append(
                f"Estimasi harga wajar katalog berada pada {_fmt_rupiah(est_rp)} "
                f"(rentang {_fmt_rupiah(low_rp)} s/d {_fmt_rupiah(high_rp)})."
            )
            return {
                "predicted_sub_category": pred_sub,
                "sub_category_confidence": confidence,
                "sub_category_used_for_pricing": pricing_sub,
                "classification_model": self.classification_model_name,
                "pricing_model": self.pricing_model_name,
                "estimated_fair_price_idr": est_rp,
                "fair_price_range_idr": [low_rp, high_rp],
                "input_price_idr": None,
                "price_anomaly_detected": False,
                "audit_status": "estimated_only",
                "audit_notes": notes,
            }

        inp_rp = int(input_price_idr)
        log_dev = float(np.log1p(inp_rp) - pred_log_price)
        non_500 = (inp_rp % 500) != 0

        if log_dev < -self.anomaly_log_threshold or (non_500 and abs(log_dev) > 0.55 and log_dev < 0):
            notes.append(
                f"Harga input {_fmt_rupiah(inp_rp)} jauh di bawah rentang wajar "
                f"({_fmt_rupiah(low_rp)} s/d {_fmt_rupiah(high_rp)}, estimasi {_fmt_rupiah(est_rp)}); "
                "waspadai salah ketik kurang nol."
            )
            status_val = "underpriced_typo_risk"
            anomaly = True
        elif log_dev > self.anomaly_log_threshold:
            notes.append(
                f"Harga input {_fmt_rupiah(inp_rp)} melampaui batas atas wajar ({_fmt_rupiah(high_rp)})."
            )
            status_val = "overpriced_outlier_risk"
            anomaly = True
        else:
            notes.append(
                f"Harga input {_fmt_rupiah(inp_rp)} konsisten dengan rentang wajar ({_fmt_rupiah(low_rp)} s/d {_fmt_rupiah(high_rp)})."
            )
            status_val = "fair_price"
            anomaly = False

        return {
            "predicted_sub_category": pred_sub,
            "sub_category_confidence": confidence,
            "sub_category_used_for_pricing": pricing_sub,
            "classification_model": self.classification_model_name,
            "pricing_model": self.pricing_model_name,
            "estimated_fair_price_idr": est_rp,
            "fair_price_range_idr": [low_rp, high_rp],
            "input_price_idr": inp_rp,
            "price_anomaly_detected": anomaly,
            "audit_status": status_val,
            "audit_notes": notes,
        }
