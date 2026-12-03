import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    ARTIFACTS_DIR,
    CATALOG_BINARY_NUMERIC_COLUMNS,
    CATALOG_CATEGORICAL_COLUMNS,
    DATA_DIR,
)
from app.ml.catalog_features import HierarchicalCatalogPreprocessor

DEFAULT_PRIVATE_PATH = DATA_DIR / "raw_private" / "master_produk_ml_ready.csv"
DEFAULT_AUDIT_PATH = DATA_DIR / "raw_private" / "audit_excluded_rows.csv"
DEFAULT_SYNTHETIC_PATH = DATA_DIR / "synthetic" / "catalog_ml_synthetic.csv"


def build_feature_matrix(include_sub_category: bool, max_tfidf_features: int = 2200) -> ColumnTransformer:
    cat_cols = list(CATALOG_CATEGORICAL_COLUMNS) + (
        ["sub_kategori_clean"] if include_sub_category else []
    )
    scale_cols = ["ukuran_cm_imputed", "log1p_ukuran_cm", "panjang_nama_kata"]
    passthrough_cols = [c for c in CATALOG_BINARY_NUMERIC_COLUMNS if c != "panjang_nama_kata"]
    return ColumnTransformer(
        transformers=[
            (
                "nama_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=max_tfidf_features,
                    sublinear_tf=True,
                ),
                "nama_barang",
            ),
            ("cat_ohe", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num_scaled", RobustScaler(), scale_cols),
            ("bin_flags", "passthrough", passthrough_cols),
        ],
        remainder="drop",
    )


def build_classification_pipeline(estimator, imbalance_mode: str = "none") -> ImbPipeline:
    steps: List[tuple[str, Any]] = [
        ("catalog_prep", HierarchicalCatalogPreprocessor(include_sub_category=False)),
        ("features", build_feature_matrix(include_sub_category=False)),
    ]
    if imbalance_mode == "smote":
        steps.append(("smote", SMOTE(random_state=42, k_neighbors=3)))
    steps.append(("clf", estimator))
    return ImbPipeline(steps)


def build_regression_pipeline(estimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("catalog_prep", HierarchicalCatalogPreprocessor(include_sub_category=True)),
            ("features", build_feature_matrix(include_sub_category=True)),
            ("reg", estimator),
        ]
    )


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstraps: int = 800,
    seed: int = 42,
) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals: List[float] = []
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        vals.append(float(metric_fn(y_true[idx], y_pred[idx])))
    low, high = np.percentile(vals, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def evaluate_multiclass(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
) -> Dict[str, Any]:
    ci_macro = bootstrap_metric_ci(
        y_true,
        y_pred,
        lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro_ci_95": ci_macro,
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": cm.tolist(),
    }


def evaluate_regression(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> Dict[str, Any]:
    y_true_rp = np.expm1(y_true_log)
    y_pred_rp = np.expm1(np.clip(y_pred_log, 7.0, 20.0))
    mape = float(np.mean(np.abs(y_true_rp - y_pred_rp) / np.maximum(y_true_rp, 1.0)) * 100.0)
    within_25pct = float(
        np.mean((np.abs(y_true_rp - y_pred_rp) / np.maximum(y_true_rp, 1.0)) <= 0.25) * 100.0
    )
    r2_ci = bootstrap_metric_ci(y_true_log, y_pred_log, r2_score)
    return {
        "r2_log": round(float(r2_score(y_true_log, y_pred_log)), 4),
        "r2_log_ci_95": r2_ci,
        "rmse_log": round(float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))), 4),
        "mae_log": round(float(mean_absolute_error(y_true_log, y_pred_log)), 4),
        "mae_idr": int(round(float(mean_absolute_error(y_true_rp, y_pred_rp)))),
        "mdae_idr": int(round(float(median_absolute_error(y_true_rp, y_pred_rp)))),
        "mape_pct": round(mape, 2),
        "within_25pct_rate": round(within_25pct, 2),
    }


def round_to_catalog_rupiah(value: float) -> int:
    return max(500, int(round(value / 500.0) * 500))


def run_audit_validation(
    audit_path: Optional[Path],
    clf_pipe,
    reg_pipe,
    anomaly_log_threshold: float,
) -> List[Dict[str, Any]]:
    if audit_path is None or not audit_path.exists():
        return []
    audit_df = pd.read_csv(audit_path)
    results: List[Dict[str, Any]] = []

    pred_sub = clf_pipe.predict(audit_df)
    pred_probs = clf_pipe.predict_proba(audit_df)
    max_conf = pred_probs.max(axis=1)

    # Gunakan sub_kategori_clean hasil normalisasi jika valid di 18 kelas, atau prediksi model jika kosong
    known_classes = set(clf_pipe.classes_)
    reg_input = audit_df.copy()
    from app.ml.catalog_features import clean_sub_category_label

    resolved_subs: List[str] = []
    for idx, row in reg_input.iterrows():
        cleaned = clean_sub_category_label(row.get("sub_kategori"))
        if cleaned in known_classes:
            resolved_subs.append(cleaned)
        else:
            resolved_subs.append(str(pred_sub[idx]))
    reg_input["sub_kategori_clean"] = resolved_subs

    pred_log_prices = reg_pipe.predict(reg_input)

    for idx, row in audit_df.iterrows():
        est_log = float(pred_log_prices[idx])
        est_rp = round_to_catalog_rupiah(float(np.expm1(est_log)))
        low_rp = round_to_catalog_rupiah(float(np.expm1(est_log - anomaly_log_threshold)))
        high_rp = round_to_catalog_rupiah(float(np.expm1(est_log + anomaly_log_threshold)))

        raw_price = row.get("harga_jual")
        has_price = pd.notna(raw_price) and str(raw_price).strip() != ""
        recorded_rp = int(float(raw_price)) if has_price else None

        if recorded_rp is None:
            ai_flag = "MISSING_PRICE_ESTIMATED"
            log_dev = None
        else:
            log_dev = round(float(np.log1p(recorded_rp) - est_log), 4)
            non_500 = (recorded_rp % 500) != 0
            if log_dev < -anomaly_log_threshold or (non_500 and abs(log_dev) > 0.55):
                ai_flag = "UNDERPRICED_TYPO_RISK"
            elif log_dev > anomaly_log_threshold:
                ai_flag = "OVERPRICED_OUTLIER_RISK"
            else:
                ai_flag = "WITHIN_FAIR_RANGE_CHECK_DUPLICATE"

        results.append(
            {
                "product_uid": str(row.get("product_uid", "")),
                "kategori": str(row.get("kategori", "")),
                "predicted_sub_kategori": str(pred_sub[idx]),
                "sub_kategori_confidence": round(float(max_conf[idx]), 4),
                "ds_exclude_reason": str(row.get("ml_exclude_reason", "")),
                "recorded_price_idr": recorded_rp,
                "estimated_fair_price_idr": est_rp,
                "fair_range_idr": [low_rp, high_rp],
                "log_price_deviation": log_dev,
                "ai_audit_flag": ai_flag,
            }
        )
    return results


def train_and_evaluate(
    data_path: Path,
    output_dir: Path,
    audit_path: Optional[Path] = None,
) -> Dict[str, Any]:
    df = pd.read_csv(data_path)
    is_synthetic = str(df["product_uid"].iloc[0]).startswith("SYN-")

    # Drop baris tanpa target valid apabila ditemukan
    df = df.dropna(subset=["sub_kategori_clean", "harga_jual", "log1p_harga_jual"]).reset_index(
        drop=True
    )

    # Pembagian tunggal 80/20 berstrata pada sub_kategori_clean SEBELUM fitting prapemrosesan apa pun
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df["sub_kategori_clean"],
        random_state=42,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Pastikan kolom ID, audit, dan harga TIDAK masuk ke X klasifikasi/regresi
    drop_for_X = ["product_uid", "ukuran_source", "harga_jual", "log1p_harga_jual"]
    X_train_full = train_df.drop(columns=[c for c in drop_for_X if c in train_df.columns])
    X_test_full = test_df.drop(columns=[c for c in drop_for_X if c in test_df.columns])

    # Untuk klasifikasi sub_kategori_clean, buang kolom target dari X
    X_train_clf = X_train_full.drop(columns=["sub_kategori_clean"])
    X_test_clf = X_test_full.drop(columns=["sub_kategori_clean"])
    y_train_clf = train_df["sub_kategori_clean"].astype(str).to_numpy()
    y_test_clf = test_df["sub_kategori_clean"].astype(str).to_numpy()
    sorted_classes = sorted(df["sub_kategori_clean"].astype(str).unique().tolist())

    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # =========================================================================
    # TUGAS A: KLASIFIKASI 18 SUB-KATEGORI PRODUK (IMBALANCED MULTICLASS)
    # =========================================================================
    dummy_clf = DummyClassifier(strategy="most_frequent")
    dummy_clf.fit(np.zeros((len(y_train_clf), 1)), y_train_clf)
    dummy_clf_pred = dummy_clf.predict(np.zeros((len(y_test_clf), 1)))
    dummy_clf_metrics = evaluate_multiclass(y_test_clf, dummy_clf_pred, sorted_classes)

    imbalance_study: List[Dict[str, Any]] = []
    imbalance_specs = [
        ("logistic_regression", "none", LogisticRegression(max_iter=1000, random_state=42)),
        (
            "logistic_regression",
            "class_weight_balanced",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        ),
        ("logistic_regression", "smote", LogisticRegression(max_iter=1000, random_state=42)),
        (
            "calibrated_linear_svc",
            "none",
            CalibratedClassifierCV(LinearSVC(dual=False, random_state=42, max_iter=5000), cv=3),
        ),
        (
            "calibrated_linear_svc",
            "class_weight_balanced",
            CalibratedClassifierCV(
                LinearSVC(dual=False, class_weight="balanced", random_state=42, max_iter=5000), cv=3
            ),
        ),
        (
            "calibrated_linear_svc",
            "smote",
            CalibratedClassifierCV(LinearSVC(dual=False, random_state=42, max_iter=5000), cv=3),
        ),
        (
            "random_forest",
            "none",
            RandomForestClassifier(n_estimators=160, max_depth=24, random_state=42, n_jobs=-1),
        ),
        (
            "random_forest",
            "class_weight_balanced",
            RandomForestClassifier(
                n_estimators=160,
                max_depth=24,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "random_forest",
            "smote",
            RandomForestClassifier(n_estimators=160, max_depth=24, random_state=42, n_jobs=-1),
        ),
    ]

    best_imb_by_family: Dict[str, tuple[str, float]] = {}
    for family, imb_mode, est in imbalance_specs:
        pipe = build_classification_pipeline(
            est, imbalance_mode=("smote" if imb_mode == "smote" else "none")
        )
        scores = cross_val_score(pipe, X_train_clf, y_train_clf, cv=cv_strat, scoring="f1_macro")
        mean_f1 = round(float(scores.mean()), 4)
        std_f1 = round(float(scores.std()), 4)
        imbalance_study.append(
            {
                "model_family": family,
                "imbalance_handling": imb_mode,
                "cv_f1_macro_mean": mean_f1,
                "cv_f1_macro_std": std_f1,
            }
        )
        if family not in best_imb_by_family or mean_f1 > best_imb_by_family[family][1]:
            best_imb_by_family[family] = (imb_mode, mean_f1)

    clf_tuning_configs = {
        "logistic_regression_v1": {
            "family": "logistic_regression",
            "estimator_fn": lambda cw: LogisticRegression(
                max_iter=1200,
                class_weight=("balanced" if cw == "class_weight_balanced" else None),
                random_state=42,
            ),
            "param_grid": {
                "clf__C": [1.0, 3.0, 6.0, 10.0],
            },
        },
        "calibrated_linear_svc_v1": {
            "family": "calibrated_linear_svc",
            "estimator_fn": lambda cw: CalibratedClassifierCV(
                LinearSVC(
                    dual=False,
                    class_weight=("balanced" if cw == "class_weight_balanced" else None),
                    max_iter=5000,
                    random_state=42,
                ),
                cv=3,
            ),
            "param_grid": {
                "clf__estimator__C": [0.5, 1.0, 2.0, 4.0],
            },
        },
        "random_forest_v1": {
            "family": "random_forest",
            "estimator_fn": lambda cw: RandomForestClassifier(
                class_weight=("balanced_subsample" if cw == "class_weight_balanced" else None),
                random_state=42,
                n_jobs=-1,
            ),
            "param_grid": {
                "clf__n_estimators": [160, 240],
                "clf__max_depth": [20, 32],
                "clf__min_samples_leaf": [1, 2],
            },
        },
    }

    clf_comparison: List[Dict[str, Any]] = [
        {
            "model_name": "dummy_majority_baseline",
            "imbalance_handling": "none",
            "best_params": {"strategy": "most_frequent"},
            "cv_f1_macro_before_tuning": 0.0,
            "cv_f1_macro_after_tuning": 0.0,
            "inference_ms_per_sample": 0.01,
            "test_metrics": {k: v for k, v in dummy_clf_metrics.items() if k != "confusion_matrix"},
        }
    ]
    trained_classifiers: Dict[str, Any] = {}

    for model_name, cfg in clf_tuning_configs.items():
        fam = cfg["family"]
        chosen_imb, pre_tune_f1 = best_imb_by_family[fam]
        base_est = cfg["estimator_fn"](chosen_imb)
        pipe = build_classification_pipeline(
            base_est, imbalance_mode=("smote" if chosen_imb == "smote" else "none")
        )
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=cfg["param_grid"],
            scoring="f1_macro",
            cv=cv_strat,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train_clf, y_train_clf)
        best_pipe = grid.best_estimator_
        trained_classifiers[model_name] = best_pipe

        t0 = time.perf_counter()
        y_pred_test = best_pipe.predict(X_test_clf)
        latency_ms = round(((time.perf_counter() - t0) / len(X_test_clf)) * 1000.0, 4)

        metrics = evaluate_multiclass(y_test_clf, y_pred_test, sorted_classes)
        # Slice analysis per kategori induk (PATUNG vs SALIB)
        slice_metrics: Dict[str, float] = {}
        for kat_val in ("PATUNG", "SALIB"):
            mask = (test_df["kategori"] == kat_val).to_numpy()
            if mask.sum() > 0:
                slice_metrics[kat_val] = round(
                    float(f1_score(y_test_clf[mask], y_pred_test[mask], average="macro", zero_division=0)),
                    4,
                )

        clf_comparison.append(
            {
                "model_name": model_name,
                "imbalance_handling": chosen_imb,
                "best_params": {k.replace("clf__", ""): v for k, v in grid.best_params_.items()},
                "cv_f1_macro_before_tuning": pre_tune_f1,
                "cv_f1_macro_after_tuning": round(float(grid.best_score_), 4),
                "inference_ms_per_sample": latency_ms,
                "slice_f1_macro_by_kategori": slice_metrics,
                "test_metrics": metrics,
            }
        )

    candidates_clf = [m for m in clf_comparison if m["model_name"] != "dummy_majority_baseline"]
    candidates_clf.sort(
        key=lambda m: (
            m["cv_f1_macro_after_tuning"],
            m["test_metrics"]["f1_macro"],
            m["test_metrics"]["f1_weighted"],
        ),
        reverse=True,
    )
    winner_clf_entry = candidates_clf[0]
    winner_clf_name = winner_clf_entry["model_name"]
    winner_clf_pipe = trained_classifiers[winner_clf_name]

    # =========================================================================
    # TUGAS B: REGRESI ESTIMASI HARGA WAJAR & AUDIT ANOMALI HARGA KATALOG
    # =========================================================================
    y_train_reg = train_df["log1p_harga_jual"].astype(float).to_numpy()
    y_test_reg = test_df["log1p_harga_jual"].astype(float).to_numpy()
    cv_reg = KFold(n_splits=5, shuffle=True, random_state=42)

    dummy_reg = DummyRegressor(strategy="median")
    dummy_reg.fit(np.zeros((len(y_train_reg), 1)), y_train_reg)
    dummy_reg_pred = dummy_reg.predict(np.zeros((len(y_test_reg), 1)))
    dummy_reg_metrics = evaluate_regression(y_test_reg, dummy_reg_pred)

    reg_tuning_configs = {
        "ridge_regression_v1": {
            "estimator": Ridge(random_state=42),
            "param_grid": {"reg__alpha": [0.25, 0.5, 1.0, 2.0, 5.0]},
        },
        "random_forest_regressor_v1": {
            "estimator": RandomForestRegressor(random_state=42, n_jobs=-1),
            "param_grid": {
                "reg__n_estimators": [120, 180],
                "reg__max_depth": [18, 28],
                "reg__min_samples_leaf": [1, 2],
            },
        },
        "gradient_boosting_regressor_v1": {
            "estimator": GradientBoostingRegressor(random_state=42),
            "param_grid": {
                "reg__n_estimators": [180, 260],
                "reg__learning_rate": [0.08, 0.12],
                "reg__max_depth": [4, 6],
                "reg__subsample": [0.85],
            },
        },
    }

    reg_comparison: List[Dict[str, Any]] = [
        {
            "model_name": "dummy_median_baseline",
            "best_params": {"strategy": "median"},
            "cv_rmse_log": round(
                float(np.sqrt(mean_squared_error(y_train_reg, np.full_like(y_train_reg, np.median(y_train_reg))))),
                4,
            ),
            "cv_r2_log": 0.0,
            "inference_ms_per_sample": 0.01,
            "test_metrics": dummy_reg_metrics,
        }
    ]
    trained_regressors: Dict[str, Any] = {}

    for reg_name, cfg in reg_tuning_configs.items():
        pipe = build_regression_pipeline(cfg["estimator"])
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=cfg["param_grid"],
            scoring="neg_root_mean_squared_error",
            cv=cv_reg,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train_full, y_train_reg)
        best_reg = grid.best_estimator_
        trained_regressors[reg_name] = best_reg

        cv_r2 = cross_val_score(best_reg, X_train_full, y_train_reg, cv=cv_reg, scoring="r2")

        t0 = time.perf_counter()
        y_pred_reg = best_reg.predict(X_test_full)
        latency_ms = round(((time.perf_counter() - t0) / len(X_test_full)) * 1000.0, 4)

        metrics = evaluate_regression(y_test_reg, y_pred_reg)
        slice_r2: Dict[str, float] = {}
        for kat_val in ("PATUNG", "SALIB"):
            mask = (test_df["kategori"] == kat_val).to_numpy()
            if mask.sum() > 0:
                slice_r2[kat_val] = round(float(r2_score(y_test_reg[mask], y_pred_reg[mask])), 4)

        reg_comparison.append(
            {
                "model_name": reg_name,
                "best_params": {k.replace("reg__", ""): v for k, v in grid.best_params_.items()},
                "cv_rmse_log": round(float(-grid.best_score_), 4),
                "cv_r2_log": round(float(cv_r2.mean()), 4),
                "inference_ms_per_sample": latency_ms,
                "slice_r2_log_by_kategori": slice_r2,
                "test_metrics": metrics,
            }
        )

    candidates_reg = [m for m in reg_comparison if m["model_name"] != "dummy_median_baseline"]
    candidates_reg.sort(
        key=lambda m: (-m["cv_rmse_log"], m["test_metrics"]["r2_log"]),
        reverse=True,
    )
    winner_reg_entry = candidates_reg[0]
    winner_reg_name = winner_reg_entry["model_name"]
    winner_reg_pipe = trained_regressors[winner_reg_name]

    # Kalibrasi interval kewajaran harga dari out-of-fold residual pada X_train
    oof_pred_log = cross_val_predict(winner_reg_pipe, X_train_full, y_train_reg, cv=cv_reg, n_jobs=-1)
    oof_abs_err = np.abs(y_train_reg - oof_pred_log)
    q95_abs_err = float(np.percentile(oof_abs_err, 95))
    anomaly_log_threshold = round(max(0.60, min(0.85, q95_abs_err * 1.35)), 4)

    audit_results = run_audit_validation(
        audit_path=audit_path,
        clf_pipe=winner_clf_pipe,
        reg_pipe=winner_reg_pipe,
        anomaly_log_threshold=anomaly_log_threshold,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    clf_bundle = {
        "pipeline": winner_clf_pipe,
        "model_name": winner_clf_name,
        "model_version": f"ds-catalog-clf-{winner_clf_name}",
        "classes": sorted_classes,
        "trained_on_synthetic": is_synthetic,
        "metrics_summary": winner_clf_entry["test_metrics"],
    }
    reg_bundle = {
        "pipeline": winner_reg_pipe,
        "model_name": winner_reg_name,
        "model_version": f"ds-catalog-reg-{winner_reg_name}",
        "anomaly_log_threshold": anomaly_log_threshold,
        "oof_q95_abs_log_error": round(q95_abs_err, 4),
        "trained_on_synthetic": is_synthetic,
        "metrics_summary": {
            "r2_log": winner_reg_entry["test_metrics"]["r2_log"],
            "rmse_log": winner_reg_entry["test_metrics"]["rmse_log"],
            "mae_idr": winner_reg_entry["test_metrics"]["mae_idr"],
            "mdae_idr": winner_reg_entry["test_metrics"]["mdae_idr"],
            "mape_pct": winner_reg_entry["test_metrics"]["mape_pct"],
        },
    }

    clf_artifact_path = output_dir / "catalog_subcategory_model.joblib"
    reg_artifact_path = output_dir / "catalog_price_model.joblib"
    joblib.dump(clf_bundle, clf_artifact_path, compress=3)
    joblib.dump(reg_bundle, reg_artifact_path, compress=3)

    clf_size_kb = round(clf_artifact_path.stat().st_size / 1024.0, 2)
    reg_size_kb = round(reg_artifact_path.stat().st_size / 1024.0, 2)

    class_counts = df["sub_kategori_clean"].value_counts().to_dict()
    report = {
        "dataset_summary": {
            "dataset_origin": (
                "synthetic_catalog_mirror"
                if is_synthetic
                else "T04_DS_MASTER_PRODUK_ML_READY"
            ),
            "is_synthetic_data": is_synthetic,
            "total_rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "num_sub_categories": len(sorted_classes),
            "max_class_count": int(max(class_counts.values())),
            "min_class_count": int(min(class_counts.values())),
            "imbalance_ratio_max_to_min": round(
                float(max(class_counts.values()) / max(min(class_counts.values()), 1)), 2
            ),
            "missing_ukuran_cm_rows": int(df["ukuran_cm_clean"].isna().sum()),
            "missing_ukuran_cm_pct": round(float(df["ukuran_cm_clean"].isna().mean() * 100.0), 2),
            "class_distribution": {k: int(v) for k, v in class_counts.items()},
        },
        "subcategory_classification": {
            "selected_model": winner_clf_name,
            "artifact_size_kb": clf_size_kb,
            "imbalance_experiments_cv5": imbalance_study,
            "model_comparison": [
                {
                    **m,
                    "test_metrics": {
                        k: v for k, v in m["test_metrics"].items() if k != "confusion_matrix"
                    },
                }
                for m in clf_comparison
            ],
            "winner_confusion_matrix": winner_clf_entry["test_metrics"]["confusion_matrix"],
            "class_labels": sorted_classes,
        },
        "price_regression_and_audit": {
            "selected_model": winner_reg_name,
            "artifact_size_kb": reg_size_kb,
            "anomaly_log_threshold": anomaly_log_threshold,
            "oof_q95_abs_log_error": round(q95_abs_err, 4),
            "model_comparison": reg_comparison,
            "ds_excluded_audit_validation": audit_results,
        },
    }

    report_path = output_dir / "catalog_evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    default_data = DEFAULT_PRIVATE_PATH if DEFAULT_PRIVATE_PATH.exists() else DEFAULT_SYNTHETIC_PATH
    default_audit = DEFAULT_AUDIT_PATH if DEFAULT_AUDIT_PATH.exists() else None

    parser = argparse.ArgumentParser(
        description="Latih dan evaluasi model klasifikasi sub-kategori & regresi harga katalog DS (T04 -> T12)."
    )
    parser.add_argument("--data", type=Path, default=default_data, help="Path CSV MASTER_PRODUK_ML_READY.")
    parser.add_argument("--audit", type=Path, default=default_audit, help="Path CSV AUDIT_EXCLUDED_ROWS.")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR, help="Folder artefak output.")
    args = parser.parse_args()

    report = train_and_evaluate(
        data_path=args.data,
        output_dir=args.output_dir,
        audit_path=args.audit,
    )
    ds_sum = report["dataset_summary"]
    clf_rep = report["subcategory_classification"]
    reg_rep = report["price_regression_and_audit"]

    print(
        f"Dataset: {ds_sum['dataset_origin']} ({ds_sum['total_rows']} rows, "
        f"imbalance {ds_sum['max_class_count']}:{ds_sum['min_class_count']} = {ds_sum['imbalance_ratio_max_to_min']}x)"
    )
    print(f"\n[Task A] Selected Sub-Category Classifier: {clf_rep['selected_model']} ({clf_rep['artifact_size_kb']} KB)")
    for m in clf_rep["model_comparison"]:
        tm = m["test_metrics"]
        print(
            f"  - {m['model_name']:26s} | imb={m['imbalance_handling']:21s} | "
            f"CV Macro-F1={m['cv_f1_macro_after_tuning']:.4f} | Test Macro-F1={tm['f1_macro']:.4f} "
            f"(Weighted={tm['f1_weighted']:.4f}, Acc={tm['accuracy']:.4f})"
        )

    print(f"\n[Task B] Selected Price & Anomaly Regressor: {reg_rep['selected_model']} ({reg_rep['artifact_size_kb']} KB)")
    for m in reg_rep["model_comparison"]:
        tm = m["test_metrics"]
        print(
            f"  - {m['model_name']:32s} | CV RMSE(log)={m['cv_rmse_log']:.4f} | "
            f"Test R2(log)={tm['r2_log']:.4f} | MdAE=Rp{tm['mdae_idr']:,} | MAPE={tm['mape_pct']:.2f}%"
        )

    if reg_rep["ds_excluded_audit_validation"]:
        print(f"\n[Audit Validation on {len(reg_rep['ds_excluded_audit_validation'])} DS Excluded Rows]")
        for item in reg_rep["ds_excluded_audit_validation"]:
            if item["product_uid"] in ("PRD-2207", "PRD-0565", "PRD-2630", "PRD-0365"):
                print(
                    f"  - {item['product_uid']} | recorded={item['recorded_price_idr']} | "
                    f"est={item['estimated_fair_price_idr']} {item['fair_range_idr']} | flag={item['ai_audit_flag']}"
                )


if __name__ == "__main__":
    main()
