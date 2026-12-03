import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import ARTIFACTS_DIR, DATA_DIR, RECEIVABLE_FEATURE_COLUMNS
from app.ml.features import ENGINEERED_FEATURE_COLUMNS, ReceivableFeatureEngineer


def build_pipeline(estimator, imbalance_mode: str = "none") -> ImbPipeline:
    steps = [
        ("feature_engineer", ReceivableFeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ]
    if imbalance_mode == "smote":
        steps.append(("smote", SMOTE(random_state=42, k_neighbors=5)))
    steps.append(("clf", estimator))
    return ImbPipeline(steps)


def bootstrap_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    scores: List[float] = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(float(f1_score(y_true[idx], y_pred[idx], zero_division=0)))
    lower, upper = np.percentile(scores, [2.5, 97.5])
    return round(float(lower), 4), round(float(upper), 4)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    ci_low, ci_high = bootstrap_f1_ci(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_ci_95": [ci_low, ci_high],
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }


def train_and_evaluate(data_path: Path, output_dir: Path) -> Dict[str, Any]:
    df = pd.read_csv(data_path)
    missing_target = int(df["is_late"].isna().sum())
    if missing_target > 0:
        df = df.dropna(subset=["is_late"]).reset_index(drop=True)

    X = df[list(RECEIVABLE_FEATURE_COLUMNS)].copy()
    y = df["is_late"].astype(int).to_numpy()
    is_synthetic = bool(df["is_synthetic_data"].all()) if "is_synthetic_data" in df.columns else False

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 0. Naive Baseline (Majority Class)
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train.fillna(0), y_train)
    dummy_pred = dummy.predict(X_test.fillna(0))
    dummy_prob = dummy.predict_proba(X_test.fillna(0))[:, 1]
    dummy_metrics = evaluate_predictions(y_test, dummy_pred, dummy_prob)

    # 1. Studi penanganan ketidakseimbangan kelas pada 5-Fold CV (sebelum tuning)
    imbalance_experiments: List[Dict[str, Any]] = []
    imbalance_candidates = [
        ("logistic_regression", "none", LogisticRegression(max_iter=1000, random_state=42)),
        (
            "logistic_regression",
            "class_weight_balanced",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        ),
        ("logistic_regression", "smote", LogisticRegression(max_iter=1000, random_state=42)),
        ("random_forest", "none", RandomForestClassifier(n_estimators=150, random_state=42)),
        (
            "random_forest",
            "class_weight_balanced",
            RandomForestClassifier(
                n_estimators=150, class_weight="balanced", random_state=42
            ),
        ),
        ("random_forest", "smote", RandomForestClassifier(n_estimators=150, random_state=42)),
        ("gradient_boosting", "none", GradientBoostingClassifier(random_state=42)),
        ("gradient_boosting", "smote", GradientBoostingClassifier(random_state=42)),
    ]

    best_imbalance_per_family: Dict[str, tuple[str, float]] = {}
    for family, imb_label, base_clf in imbalance_candidates:
        pipe_mode = "smote" if imb_label == "smote" else "none"
        pipe = build_pipeline(base_clf, imbalance_mode=pipe_mode)
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        mean_f1 = round(float(cv_f1.mean()), 4)
        std_f1 = round(float(cv_f1.std()), 4)
        imbalance_experiments.append(
            {
                "model_family": family,
                "imbalance_strategy": imb_label,
                "cv_f1_mean": mean_f1,
                "cv_f1_std": std_f1,
            }
        )
        if family not in best_imbalance_per_family or mean_f1 > best_imbalance_per_family[family][1]:
            best_imbalance_per_family[family] = (imb_label, mean_f1)

    # 2. Hyperparameter Tuning (GridSearchCV 5-Fold Stratified) untuk 3 keluarga model
    search_configs = {
        "logistic_regression_v1": {
            "display_name": "Logistic Regression",
            "imbalance": best_imbalance_per_family["logistic_regression"][0],
            "baseline_cv_f1": next(
                r["cv_f1_mean"]
                for r in imbalance_experiments
                if r["model_family"] == "logistic_regression" and r["imbalance_strategy"] == "none"
            ),
            "pre_tune_cv_f1": best_imbalance_per_family["logistic_regression"][1],
            "estimator": LogisticRegression(
                max_iter=2000,
                class_weight=(
                    "balanced"
                    if best_imbalance_per_family["logistic_regression"][0] == "class_weight_balanced"
                    else None
                ),
                random_state=42,
            ),
            "param_grid": {
                "clf__C": [0.05, 0.2, 0.5, 1.0, 2.5, 5.0],
                "clf__solver": ["lbfgs"],
            },
        },
        "random_forest_v1": {
            "display_name": "Random Forest",
            "imbalance": best_imbalance_per_family["random_forest"][0],
            "baseline_cv_f1": next(
                r["cv_f1_mean"]
                for r in imbalance_experiments
                if r["model_family"] == "random_forest" and r["imbalance_strategy"] == "none"
            ),
            "pre_tune_cv_f1": best_imbalance_per_family["random_forest"][1],
            "estimator": RandomForestClassifier(
                class_weight=(
                    "balanced"
                    if best_imbalance_per_family["random_forest"][0] == "class_weight_balanced"
                    else None
                ),
                random_state=42,
            ),
            "param_grid": {
                "clf__n_estimators": [120, 200, 300],
                "clf__max_depth": [4, 6, 8, None],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", 0.7],
            },
        },
        "gradient_boosting_v1": {
            "display_name": "Gradient Boosting",
            "imbalance": best_imbalance_per_family["gradient_boosting"][0],
            "baseline_cv_f1": next(
                r["cv_f1_mean"]
                for r in imbalance_experiments
                if r["model_family"] == "gradient_boosting" and r["imbalance_strategy"] == "none"
            ),
            "pre_tune_cv_f1": best_imbalance_per_family["gradient_boosting"][1],
            "estimator": GradientBoostingClassifier(random_state=42),
            "param_grid": {
                "clf__n_estimators": [80, 140, 200],
                "clf__learning_rate": [0.03, 0.06, 0.10],
                "clf__max_depth": [2, 3, 4],
                "clf__subsample": [0.8, 1.0],
            },
        },
    }

    comparison_results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, ImbPipeline] = {}

    for model_key, cfg in search_configs.items():
        pipe_mode = "smote" if cfg["imbalance"] == "smote" else "none"
        pipe = build_pipeline(cfg["estimator"], imbalance_mode=pipe_mode)

        t0 = time.perf_counter()
        grid = GridSearchCV(
            pipe,
            param_grid=cfg["param_grid"],
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 3)

        best_pipe: ImbPipeline = grid.best_estimator_
        fitted_models[model_key] = best_pipe

        t_inf = time.perf_counter()
        y_pred = best_pipe.predict(X_test)
        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        inf_ms_per_row = round(((time.perf_counter() - t_inf) * 1000.0) / len(X_test), 4)

        test_metrics = evaluate_predictions(y_test, y_pred, y_prob)
        comparison_results.append(
            {
                "model_key": model_key,
                "display_name": cfg["display_name"],
                "imbalance_strategy": cfg["imbalance"],
                "baseline_cv_f1_no_imbalance": cfg["baseline_cv_f1"],
                "pre_tune_cv_f1": cfg["pre_tune_cv_f1"],
                "tuned_cv_f1": round(float(grid.best_score_), 4),
                "best_params": grid.best_params_,
                "train_search_seconds": train_sec,
                "inference_ms_per_sample": inf_ms_per_row,
                "holdout_test": test_metrics,
            }
        )

    # Pilih model produksi berdasarkan skor 5-Fold Stratified CV pada data latih
    # agar data uji hold-out tetap murni bebas bias seleksi model.
    comparison_results.sort(
        key=lambda item: (
            item["tuned_cv_f1"],
            item["holdout_test"]["f1"],
            item["holdout_test"]["roc_auc"],
        ),
        reverse=True,
    )
    winner = comparison_results[0]
    winner_key = winner["model_key"]
    winner_pipe = fitted_models[winner_key]

    # Analisis sub-kelompok (slice analysis) berdasarkan durasi termin pendek (<=45) vs panjang (>=60)
    y_win_pred = winner_pipe.predict(X_test)
    short_mask = (X_test["default_term_days"] <= 45).to_numpy()
    long_mask = ~short_mask
    slice_analysis = {
        "short_term_le_45d": {
            "count": int(short_mask.sum()),
            "f1": round(float(f1_score(y_test[short_mask], y_win_pred[short_mask], zero_division=0)), 4),
        },
        "long_term_ge_60d": {
            "count": int(long_mask.sum()),
            "f1": round(float(f1_score(y_test[long_mask], y_win_pred[long_mask], zero_division=0)), 4),
        },
    }

    # Ekstrak bobot kepentingan fitur
    clf_step = winner_pipe.named_steps["clf"]
    if hasattr(clf_step, "feature_importances_"):
        raw_imp = clf_step.feature_importances_
    elif hasattr(clf_step, "coef_"):
        raw_imp = np.abs(clf_step.coef_[0])
    else:
        raw_imp = np.ones(len(ENGINEERED_FEATURE_COLUMNS))

    feature_importance = sorted(
        [
            {"feature": feat, "importance": round(float(val), 4)}
            for feat, val in zip(ENGINEERED_FEATURE_COLUMNS, raw_imp)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "risk_model.joblib"
    bundle = {
        "pipeline": winner_pipe,
        "model_name": winner_key,
        "display_name": winner["display_name"],
        "model_version": "1.0.0",
        "is_trained_on_synthetic": is_synthetic,
        "feature_columns": list(RECEIVABLE_FEATURE_COLUMNS),
        "engineered_columns": list(ENGINEERED_FEATURE_COLUMNS),
        "holdout_metrics": winner["holdout_test"],
    }
    joblib.dump(bundle, artifact_path)
    artifact_kb = round(artifact_path.stat().st_size / 1024.0, 2)

    report = {
        "dataset_path": str(data_path.relative_to(PROJECT_ROOT)),
        "is_synthetic_data": is_synthetic,
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_distribution": {
            "on_time_0": int((y == 0).sum()),
            "late_1": int((y == 1).sum()),
            "late_ratio": round(float(y.mean()), 4),
        },
        "missing_values": {
            col: int(X[col].isna().sum()) for col in RECEIVABLE_FEATURE_COLUMNS if X[col].isna().any()
        },
        "dummy_majority_baseline": dummy_metrics,
        "imbalance_study_5fold_cv": imbalance_experiments,
        "model_comparison": comparison_results,
        "selected_model": {
            "model_key": winner_key,
            "display_name": winner["display_name"],
            "model_version": "1.0.0",
            "artifact_size_kb": artifact_kb,
            "slice_analysis": slice_analysis,
            "feature_importance": feature_importance,
        },
    }

    report_path = output_dir / "risk_evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Latih, tuning, dan evaluasi model klasifikasi risiko piutang Maltajaya."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR / "synthetic" / "receivables_synthetic.csv",
        help="Path CSV dataset pelatihan (sintetis maupun hasil olahan DS).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Direktori penyimpanan model dan laporan evaluasi.",
    )
    args = parser.parse_args()

    report = train_and_evaluate(args.data, args.output_dir)
    sel = report["selected_model"]
    print(f"Selected model: {sel['model_key']} ({sel['display_name']}) | Artifact: {sel['artifact_size_kb']} KB")
    for row in report["model_comparison"]:
        m = row["holdout_test"]
        print(
            f"  - {row['display_name']:20s} | imb={row['imbalance_strategy']:21s} "
            f"| CV_F1={row['tuned_cv_f1']:.4f} | Test_F1={m['f1']:.4f} "
            f"(P={m['precision']:.4f}, R={m['recall']:.4f}, AUC={m['roc_auc']:.4f})"
        )


if __name__ == "__main__":
    main()
