"""
EvalFat AI — 5×5 Repeated K-Fold Benchmark & Interactive Model Exporter
=======================================================================

สคริปต์ Python เดี่ยวครบวงจร (ไม่เชื่อมกับ `vision_pipeline.py` และไม่ใช้ Notebook):
1. วิเคราะห์ฐานข้อมูล `final_data.csv` (Multicollinearity / VIF / Outliers) และ
   เปรียบเทียบโมเดลทำนาย `% Body Fat` ด้วย 5×5 Repeated K-Fold Cross-Validation
2. เปิดเมนู Interactive ใน Terminal ให้เลือกชุดข้อมูลและโมเดลที่ต้องการ (1 ตัวหรือหลายตัว)
   เพื่อ Refit บนข้อมูลเต็มชุด, Export เป็น `.joblib` / `.cbm` + `model_config.json`
   และรัน Smoke Test โหลดกลับมาทำนายจริงเพื่อยืนยันว่าไฟล์สมบูรณ์

Installation:
-------------
python -m pip install pandas numpy scikit-learn statsmodels matplotlib joblib

Example Usage:
--------------
# 1) รัน Benchmark + เปิดเมนู Interactive เลือก Export โมเดล
python benchmark_and_export.py \
    --data /Users/rifhan/Desktop/PSU_COMSCI/code_evalfat/student/Data/final_data.csv \
    --output-dir ./benchmark_outputs

# 2) รันแบบไม่โต้ตอบ (--no-interactive) พร้อมสั่ง Export ผ่าน CLI ตรงๆ
python benchmark_and_export.py \
    --data /Users/rifhan/Desktop/PSU_COMSCI/code_evalfat/student/Data/final_data.csv \
    --output-dir ./benchmark_outputs \
    --no-interactive \
    --export-exp vision4_cleaned \
    --export-models "BayesianRidge,RidgeCV"
"""

from __future__ import annotations

import os

# จำกัดจำนวน thread ก่อน import numpy / sklearn เพื่อไม่ให้แย่ง CPU ตอนรัน CV บน macOS
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import re
import subprocess
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

INSTALL_CMD = (
    "python -m pip install pandas numpy scikit-learn statsmodels matplotlib joblib"
)

try:
    import joblib
    import matplotlib

    # ตั้ง Agg backend ก่อน import pyplot เพื่อให้เซฟ PNG โดยไม่เปิดหน้าต่าง GUI
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        GradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct, WhiteKernel
    from sklearn.linear_model import (
        BayesianRidge,
        ElasticNet,
        HuberRegressor,
        LinearRegression,
        RidgeCV,
    )
    from sklearn.model_selection import KFold, RepeatedKFold, cross_validate
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    from sklearn.svm import SVR
    from statsmodels.stats.outliers_influence import variance_inflation_factor
except ImportError as exc:
    print(
        f"[ERROR] ไม่พบไลบรารีที่จำเป็น: {exc}\n"
        f"กรุณาติดตั้งด้วยคำสั่ง:\n  {INSTALL_CMD}",
        file=sys.stderr,
    )
    sys.exit(1)

# ตรวจจับ CatBoost อัตโนมัติ (ถ้าติดตั้งไว้ใน .venv จะเพิ่มเข้ามาในตาราง กราฟ และเมนู Export)
try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except ImportError:
    CatBoostRegressor = None  # type: ignore[assignment,misc]
    HAS_CATBOOST = False

TARGET_COL = "BodyFat"
VISION_5_FEATURES = ["Age", "BMI", "Abdomen", "WHtR", "Hip"]
VISION_4_FEATURES = ["Age", "BMI", "Abdomen", "WHtR"]
OUTLIER_RULE_DESC = "BodyFat >= 2.0 and BMI <= 42.0"
DATASET_SCOPE_NOTE = "Trained on adult male anthropometric dataset (age 22-81)"
PLOT_DPI = 160


@dataclass
class ExperimentRecord:
    """Container for one benchmark experiment and its CV results."""

    key: str
    title: str
    menu_note: str
    csv_filename: str
    df: pd.DataFrame
    feature_cols: List[str]
    cleaned: bool
    cv_df: Optional[pd.DataFrame] = None


def slugify_name(name: str) -> str:
    """Convert a model name into a clean filesystem-safe slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "model"


def model_supports_return_std(estimator: Any) -> bool:
    """Check whether a Pipeline or estimator natively supports `predict(..., return_std=True)`."""
    final_est = estimator.steps[-1][1] if isinstance(estimator, Pipeline) else estimator
    return isinstance(final_est, (BayesianRidge, GaussianProcessRegressor))


def is_catboost_model(estimator: Any) -> bool:
    """Check whether an estimator is a CatBoostRegressor instance."""
    return HAS_CATBOOST and CatBoostRegressor is not None and isinstance(estimator, CatBoostRegressor)


# ---------------------------------------------------------------------------
# 1. Data Diagnostics
# ---------------------------------------------------------------------------
def run_diagnostics(df: pd.DataFrame, feature_cols: List[str]) -> pd.Series:
    """Print dataset shape, duplicates, summary stats, correlations, VIF, and extreme outliers."""
    print("=" * 80)
    print("1. DATA DIAGNOSTICS")
    print("=" * 80)
    print(f"Shape           : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Duplicate rows  : {int(df.duplicated().sum())}")
    print(f"Target column   : {TARGET_COL}")
    print(f"Feature columns : {len(feature_cols)} -> {feature_cols}")

    print("\n--- Summary Statistics (count, mean, std, min, 50%, max) ---")
    stats = df.describe().T[["count", "mean", "std", "min", "50%", "max"]]
    print(stats.round(4).to_string())

    print(f"\n--- Correlation with '{TARGET_COL}' (descending) ---")
    corr_matrix = df[feature_cols + [TARGET_COL]].corr(numeric_only=True)
    corr_target = corr_matrix[TARGET_COL].drop(TARGET_COL).sort_values(ascending=False)
    corr_df = pd.DataFrame(
        {
            "Feature": corr_target.index,
            "r_with_BodyFat": corr_target.values,
            "abs_r": np.abs(corr_target.values),
        }
    )
    print(corr_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n--- Highly Correlated Feature Pairs (|r| > 0.85) ---")
    feat_corr = df[feature_cols].corr(numeric_only=True)
    high_pairs: List[Tuple[str, str, float]] = []
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            r_val = float(feat_corr.iloc[i, j])
            if abs(r_val) > 0.85:
                high_pairs.append((feature_cols[i], feature_cols[j], r_val))
    high_pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    if high_pairs:
        for f1, f2, r_val in high_pairs:
            print(f"  {f1:<12} <-> {f2:<12} : r = {r_val:+.4f}")
    else:
        print("  (ไม่พบคู่ฟีเจอร์ที่มี |r| > 0.85)")

    print("\n--- Variance Inflation Factor (VIF) after StandardScaler ---")
    X_scaled = StandardScaler().fit_transform(df[feature_cols].to_numpy(dtype=np.float64))
    vif_rows = [
        {"Feature": col, "VIF": float(variance_inflation_factor(X_scaled, idx))}
        for idx, col in enumerate(feature_cols)
    ]
    vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
    print(vif_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    outlier_mask = (df[TARGET_COL] < 2.0) | (df["BMI"] > 42.0)
    print(f"\n--- Extreme Outliers (BodyFat < 2.0 or BMI > 42.0): {int(outlier_mask.sum())} rows ---")
    if outlier_mask.any():
        show_cols = [c for c in [TARGET_COL, "Age", "BMI", "Abdomen", "WHtR", "Hip"] if c in df.columns]
        print(df.loc[outlier_mask, show_cols].to_string())
    else:
        print("  (ไม่พบแถวที่เข้าเกณฑ์ Outlier สุดขั้ว)")

    return outlier_mask


# ---------------------------------------------------------------------------
# 2. Model Definitions
# ---------------------------------------------------------------------------
def build_models(include_gpr: bool = False) -> Dict[str, Any]:
    """Build fresh regression model instances with leakage-safe Pipelines."""
    alphas = np.logspace(-2, 3, 25)
    models: Dict[str, Any] = {
        "Spline + BayesianRidge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("spline", SplineTransformer(n_knots=4, degree=2)),
                ("model", BayesianRidge()),
            ]
        ),
        "Spline + RidgeCV": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("spline", SplineTransformer(n_knots=4, degree=2)),
                ("model", RidgeCV(alphas=alphas)),
            ]
        ),
        "BayesianRidge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", BayesianRidge()),
            ]
        ),
        "RidgeCV": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=alphas)),
            ]
        ),
        "HuberRegressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", HuberRegressor(max_iter=300, alpha=1.0)),
            ]
        ),
        "ElasticNet": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", ElasticNet(alpha=0.2, l1_ratio=0.5)),
            ]
        ),
        "PLS (n=3)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", PLSRegression(n_components=3)),
            ]
        ),
        "SVR (Linear)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="linear", C=1.0, epsilon=0.5)),
            ]
        ),
        "SVR (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.5)),
            ]
        ),
        "OLS (Linear)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=80, max_depth=8, min_samples_leaf=2, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.04, max_depth=3, subsample=0.8, random_state=42
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=80, max_depth=8, min_samples_leaf=2, random_state=42
        ),
    }

    if include_gpr:
        kernel = ConstantKernel(1.0) * DotProduct(sigma_0=1.0) + WhiteKernel(noise_level=0.5)
        models["GPR (Dot+White)"] = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    GaussianProcessRegressor(
                        kernel=kernel, normalize_y=True, random_state=42
                    ),
                ),
            ]
        )

    if HAS_CATBOOST and CatBoostRegressor is not None:
        models["CatBoost (d=3, L2=15)"] = CatBoostRegressor(
            iterations=500,
            learning_rate=0.03,
            depth=3,
            l2_leaf_reg=15,
            random_seed=42,
            thread_count=1,
            verbose=0,
        )

    return models


# ---------------------------------------------------------------------------
# 3. 5×5 Repeated K-Fold Cross-Validation
# ---------------------------------------------------------------------------
def evaluate_models_cv(
    exp: ExperimentRecord,
    models: Dict[str, Any],
) -> pd.DataFrame:
    """Run 5×5 Repeated K-Fold CV on one experiment and return sorted results DataFrame."""
    X = exp.df[exp.feature_cols].to_numpy(dtype=np.float64)
    y = exp.df[TARGET_COL].to_numpy(dtype=np.float64)

    cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    rows: List[Dict[str, Any]] = []
    for name, estimator in models.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = cross_validate(
                estimator,
                X,
                y,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                n_jobs=1,
            )

        cv_mae = -res["test_mae"]
        cv_rmse = -res["test_rmse"]
        cv_r2 = res["test_r2"]
        tr_rmse = -res["train_rmse"]

        mean_mae = float(np.mean(cv_mae))
        sd_mae = float(np.std(cv_mae, ddof=1))
        mean_rmse = float(np.mean(cv_rmse))
        sd_rmse = float(np.std(cv_rmse, ddof=1))
        mean_r2 = float(np.mean(cv_r2))
        mean_tr_rmse = float(np.mean(tr_rmse))
        overfit_gap = mean_rmse - mean_tr_rmse

        rows.append(
            {
                "Model": name,
                "MAE_mean": round(mean_mae, 4),
                "MAE_sd": round(sd_mae, 4),
                "MAE ± SD": f"{mean_mae:.3f} ± {sd_mae:.3f}",
                "RMSE_mean": round(mean_rmse, 4),
                "RMSE_sd": round(sd_rmse, 4),
                "RMSE ± SD": f"{mean_rmse:.3f} ± {sd_rmse:.3f}",
                "R2": round(mean_r2, 4),
                "Train_RMSE": round(mean_tr_rmse, 4),
                "Overfit_Gap": round(overfit_gap, 4),
                "Std?": "Yes" if model_supports_return_std(estimator) else "No",
            }
        )

    result_df = pd.DataFrame(rows).sort_values("RMSE_mean", ascending=True).reset_index(drop=True)

    print("\n" + "=" * 80)
    print(f"EXPERIMENT [{exp.key}]: {exp.title}  (n={len(exp.df)}, features={len(exp.feature_cols)})")
    print("=" * 80)
    display_cols = ["Model", "MAE ± SD", "RMSE ± SD", "R2", "Train_RMSE", "Overfit_Gap", "Std?"]
    print(result_df[display_cols].to_string(index=False))

    return result_df


# ---------------------------------------------------------------------------
# 4. Out-of-Fold Uncertainty Calibration (BayesianRidge ± std)
# ---------------------------------------------------------------------------
def evaluate_uncertainty_oof(
    df: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
) -> pd.DataFrame:
    """Evaluate 5-Fold OOF uncertainty calibration (±1.0 std and ±1.96 std) via BayesianRidge."""
    print("\n" + "=" * 80)
    print("4. UNCERTAINTY CALIBRATION CHECK (5-Fold OOF BayesianRidge ± std)")
    print("=" * 80)

    y = df[TARGET_COL].to_numpy(dtype=np.float64)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    rows: List[Dict[str, Any]] = []
    for label, cols in feature_sets.items():
        X = df[cols].to_numpy(dtype=np.float64)
        oof_pred = np.zeros(len(df), dtype=np.float64)
        oof_std = np.zeros(len(df), dtype=np.float64)

        for train_idx, test_idx in kf.split(X):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[train_idx])
            X_te = scaler.transform(X[test_idx])

            model = BayesianRidge()
            model.fit(X_tr, y[train_idx])
            pred, std = model.predict(X_te, return_std=True)
            oof_pred[test_idx] = pred
            oof_std[test_idx] = std

        abs_err = np.abs(y - oof_pred)
        picp_68 = float(np.mean(abs_err <= 1.0 * oof_std) * 100.0)
        picp_95 = float(np.mean(abs_err <= 1.96 * oof_std) * 100.0)
        mean_std = float(np.mean(oof_std))

        rows.append(
            {
                "Feature_Set": label,
                "n_features": len(cols),
                "mean_std": round(mean_std, 4),
                "PICP_68 (%)": round(picp_68, 2),
                "PICP_95 (%)": round(picp_95, 2),
            }
        )

    unc_df = pd.DataFrame(rows)
    print(unc_df.to_string(index=False))
    return unc_df


# ---------------------------------------------------------------------------
# 5. Benchmark Comparison Chart (160 DPI)
# ---------------------------------------------------------------------------
def plot_benchmark_comparison(
    df_all12: pd.DataFrame,
    df_vision4: pd.DataFrame,
    output_path: Path,
) -> None:
    """Create 2-panel horizontal bar chart comparing All-12 vs Vision-4 and Overfit Gap."""
    ordered = df_all12.sort_values("RMSE_mean", ascending=False).reset_index(drop=True)
    v4_map = df_vision4.set_index("Model")["RMSE_mean"].to_dict()

    models = ordered["Model"].tolist()
    all12_rmse = ordered["RMSE_mean"].to_numpy(dtype=np.float64)
    v4_rmse = np.array([v4_map[m] for m in models], dtype=np.float64)
    train_rmse = ordered["Train_RMSE"].to_numpy(dtype=np.float64)
    gaps = ordered["Overfit_Gap"].to_numpy(dtype=np.float64)

    y_pos = np.arange(len(models))
    bar_h = 0.36

    fig_h = max(6.8, 0.52 * len(models) + 2.2)
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(15.5, fig_h), sharey=True)

    # Left: All 12 vs Vision-4 CV RMSE
    b_all = ax_left.barh(
        y_pos + bar_h / 2, all12_rmse, height=bar_h, label="All 12 Features", color="#2B6CB0"
    )
    b_v4 = ax_left.barh(
        y_pos - bar_h / 2,
        v4_rmse,
        height=bar_h,
        label="Vision-4 (Age, BMI, Abdomen, WHtR)",
        color="#ED8936",
    )
    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels(models, fontsize=9.5)
    ax_left.set_xlabel("5×5 Repeated CV RMSE (Lower is Better)")
    ax_left.set_title("CV RMSE: All 12 Features vs Vision-4", fontsize=12, fontweight="bold", pad=36)
    ax_left.grid(axis="x", alpha=0.3)
    ax_left.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9.5)

    max_left = float(max(np.max(all12_rmse), np.max(v4_rmse)))
    ax_left.set_xlim(0, max_left * 1.18)
    for bars in (b_all, b_v4):
        for bar in bars:
            w = bar.get_width()
            ax_left.text(
                w + max_left * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.2f}",
                va="center",
                ha="left",
                fontsize=8.2,
            )

    # Right: Overfitting Check (Train RMSE vs CV Test RMSE on All 12)
    b_tr = ax_right.barh(
        y_pos + bar_h / 2, train_rmse, height=bar_h, label="Train RMSE", color="#68D391"
    )
    b_cv = ax_right.barh(
        y_pos - bar_h / 2, all12_rmse, height=bar_h, label="CV Test RMSE", color="#2B6CB0"
    )
    ax_right.set_xlabel("RMSE (All 12 Features)")
    ax_right.set_title("Overfitting Check: Train RMSE vs CV Test RMSE", fontsize=12, fontweight="bold", pad=36)
    ax_right.grid(axis="x", alpha=0.3)
    ax_right.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9.5)

    max_right = float(max(np.max(all12_rmse), np.max(train_rmse)))
    ax_right.set_xlim(0, max_right * 1.28)
    for bar, gap in zip(b_cv, gaps):
        w = bar.get_width()
        gap_color = "#C53030" if gap > 1.0 else "#2F855A"
        ax_right.text(
            w + max_right * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"Gap {gap:+.2f}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=gap_color,
        )
    for bar in b_tr:
        w = bar.get_width()
        ax_right.text(
            w + max_right * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#2D3748",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Model Refit, Export & Smoke-Test Verification
# ---------------------------------------------------------------------------
def verify_exported_model(
    model_path: Path,
    model_format: str,
    X_sample: np.ndarray,
    y_actual: float,
    fallback_std: float,
) -> Tuple[float, Optional[float]]:
    """Reload exported model from disk and run a 1-row prediction smoke test."""
    if model_format == "catboost_cbm":
        if not HAS_CATBOOST or CatBoostRegressor is None:
            raise RuntimeError("CatBoost is unavailable for smoke-test reload.")
        loaded = CatBoostRegressor()
        loaded.load_model(str(model_path))
        pred_val = float(np.asarray(loaded.predict(X_sample)).reshape(-1)[0])
        return pred_val, None

    loaded = joblib.load(model_path)
    if isinstance(loaded, Pipeline):
        final_est = loaded[-1]
        if isinstance(final_est, (BayesianRidge, GaussianProcessRegressor)):
            X_trans = loaded[:-1].transform(X_sample)
            pred, std = final_est.predict(X_trans, return_std=True)
            return float(np.asarray(pred).reshape(-1)[0]), float(np.asarray(std).reshape(-1)[0])
    elif isinstance(loaded, (BayesianRidge, GaussianProcessRegressor)):
        pred, std = loaded.predict(X_sample, return_std=True)
        return float(np.asarray(pred).reshape(-1)[0]), float(np.asarray(std).reshape(-1)[0])

    pred_val = float(np.asarray(loaded.predict(X_sample)).reshape(-1)[0])
    _ = fallback_std  # documented in model_config.json for callers
    _ = y_actual
    return pred_val, None


def export_single_model(
    exp: ExperimentRecord,
    model_name: str,
    include_gpr: bool,
    output_dir: Path,
) -> Path:
    """Refit a fresh model instance on 100% of exp.df, save model + config, and smoke-test it."""
    assert exp.cv_df is not None
    fresh_models = build_models(include_gpr=include_gpr)
    if model_name not in fresh_models:
        raise ValueError(f"ไม่พบโมเดลชื่อ '{model_name}' ในรายการโมเดลที่รองรับ")

    estimator = fresh_models[model_name]
    X_full = exp.df[exp.feature_cols].to_numpy(dtype=np.float64)
    y_full = exp.df[TARGET_COL].to_numpy(dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(X_full, y_full)

    model_slug = slugify_name(model_name)
    export_dir = output_dir / "exported_models" / exp.key / model_slug
    export_dir.mkdir(parents=True, exist_ok=True)

    if is_catboost_model(estimator):
        model_format = "catboost_cbm"
        model_file = "model.cbm"
        model_path = export_dir / model_file
        estimator.save_model(str(model_path))
    else:
        model_format = "joblib"
        model_file = "model.joblib"
        model_path = export_dir / model_file
        joblib.dump(estimator, model_path)

    cv_row = exp.cv_df.loc[exp.cv_df["Model"] == model_name].iloc[0]
    supports_std = model_supports_return_std(estimator)
    fallback_std = float(cv_row["RMSE_mean"])

    feature_stats: Dict[str, Dict[str, float]] = {}
    for col in exp.feature_cols:
        series = exp.df[col].astype(float)
        feature_stats[col] = {
            "min": round(float(series.min()), 4),
            "median": round(float(series.median()), 4),
            "max": round(float(series.max()), 4),
        }

    config = {
        "model_name": model_name,
        "model_slug": model_slug,
        "model_format": model_format,
        "model_file": model_file,
        "experiment_key": exp.key,
        "experiment_title": exp.title,
        "cleaned_outliers": exp.cleaned,
        "outlier_rule": OUTLIER_RULE_DESC if exp.cleaned else None,
        "target_column": TARGET_COL,
        "feature_columns": exp.feature_cols,
        "n_train_rows": int(len(exp.df)),
        "supports_return_std": supports_std,
        "cv_metrics": {
            "mae_mean": float(cv_row["MAE_mean"]),
            "mae_sd": float(cv_row["MAE_sd"]),
            "rmse_mean": float(cv_row["RMSE_mean"]),
            "rmse_sd": float(cv_row["RMSE_sd"]),
            "r2_mean": float(cv_row["R2"]),
            "train_rmse": float(cv_row["Train_RMSE"]),
            "overfit_gap": float(cv_row["Overfit_Gap"]),
        },
        "fallback_uncertainty_std": round(fallback_std, 4),
        "feature_stats": feature_stats,
        "dataset_scope_note": DATASET_SCOPE_NOTE,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }

    config_path = export_dir / "model_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # Smoke Test: โหลดไฟล์โมเดลกลับมาทำนายแถวตัวอย่างที่ 1 เพื่อยืนยันว่าไฟล์ไม่เสีย
    X_sample = X_full[:1]
    y_actual = float(y_full[0])
    pred_val, std_val = verify_exported_model(
        model_path=model_path,
        model_format=model_format,
        X_sample=X_sample,
        y_actual=y_actual,
        fallback_std=fallback_std,
    )

    std_info = (
        f"± {std_val:.2f} (native std)"
        if std_val is not None
        else f"(fallback CV RMSE = ±{fallback_std:.2f})"
    )
    print(f"  ✅ Exported: {model_name} [{exp.key}]")
    print(f"     - Model file : {model_path}")
    print(f"     - Config     : {config_path}")
    print(f"     - Smoke Test : Predicted = {pred_val:.2f}% {std_info} | Actual = {y_actual:.2f}%")
    return export_dir


def parse_model_selection(
    raw_input: str,
    ranked_models: List[str],
) -> Optional[List[str]]:
    """Parse interactive model selection string ('1', '1,3,5', 'top3', 'all')."""
    text = raw_input.strip().lower()
    if text == "all":
        return list(ranked_models)
    if text == "top3":
        return list(ranked_models[:3])

    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return None

    selected: List[str] = []
    seen = set()
    for p in parts:
        if not p.isdigit():
            return None
        idx = int(p)
        if idx < 1 or idx > len(ranked_models):
            return None
        name = ranked_models[idx - 1]
        if name not in seen:
            selected.append(name)
            seen.add(name)
    return selected if selected else None


def run_interactive_export_menu(
    exp_map: Dict[str, ExperimentRecord],
    include_gpr: bool,
    output_dir: Path,
    chart_path: Optional[Path] = None,
) -> List[Path]:
    """Run interactive terminal loop allowing user to export models from All-12 or Vision-4."""
    menu_order = [
        "all12_cleaned",
        "vision4_cleaned",
    ]
    exported_dirs: List[Path] = []

    print("\n" + "=" * 80)
    print("6. INTERACTIVE MODEL EXPORT MENU")
    print("=" * 80)
    if chart_path is not None:
        print(f"📊 เปิดกราฟเปรียบเทียบให้ดูแล้วที่: {chart_path.resolve()}")
        print("   (ดูกราฟก่อน แล้วค่อยเลือกชุดข้อมูลและโมเดลด้านล่างได้เลย)")

    while True:
        print("\nเลือกชุดข้อมูลที่ต้องการ Export โมเดล:")
        for idx, key in enumerate(menu_order, start=1):
            exp = exp_map[key]
            assert exp.cv_df is not None
            top_row = exp.cv_df.iloc[0]
            note = f" {exp.menu_note}" if exp.menu_note else ""
            print(
                f"  {idx}) {key:<15} — {exp.title} "
                f"({len(exp.feature_cols)} features, n={len(exp.df)}){note}\n"
                f"     └─ อันดับ 1: {top_row['Model']} (CV RMSE = {top_row['RMSE_mean']:.3f})"
            )
        print("  q) จบการทำงาน (Exit)")

        try:
            choice = input(f"\nเลือกหมายเลขชุดข้อมูล (1-{len(menu_order)} หรือ q): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nหยุดเมนูโต้ตอบ")
            break

        if choice == "q":
            break
        if not choice.isdigit() or not (1 <= int(choice) <= len(menu_order)):
            print(f"[WARN] ตัวเลือกไม่ถูกต้อง กรุณาพิมพ์เลข 1-{len(menu_order)} หรือ q")
            continue

        chosen_exp = exp_map[menu_order[int(choice) - 1]]
        assert chosen_exp.cv_df is not None

        # Step 2: แสดงตารางโมเดลของชุดที่เลือกพร้อมเลขลำดับ
        while True:
            print(f"\n--- รายการโมเดลสำหรับชุด '{chosen_exp.key}' (เรียงตาม CV RMSE จากน้อยไปมาก) ---")
            table = chosen_exp.cv_df.copy()
            table.insert(0, "No.", np.arange(1, len(table) + 1))
            show_cols = ["No.", "Model", "MAE ± SD", "RMSE ± SD", "R2", "Overfit_Gap", "Std?"]
            print(table[show_cols].to_string(index=False))

            print(
                "\nวิธีเลือก: พิมพ์เลขตัวเดียว (เช่น 1), หลายตัวคั่นคอมมา (เช่น 1,3,5), "
                "'top3', 'all', หรือ 'b' เพื่อย้อนกลับ"
            )
            try:
                model_input = input("เลือกโมเดลที่จะ Export: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nหยุดเมนูโต้ตอบ")
                return exported_dirs

            if model_input.lower() == "b":
                break

            ranked_names = chosen_exp.cv_df["Model"].tolist()
            selected_models = parse_model_selection(model_input, ranked_names)
            if selected_models is None:
                print(
                    f"[WARN] รูปแบบไม่ถูกต้อง กรุณาใส่เลข 1-{len(ranked_names)} "
                    "(เช่น 1,3), 'top3', 'all' หรือ 'b'"
                )
                continue

            print(f"\nกำลัง Refit และ Export {len(selected_models)} โมเดลจากชุด '{chosen_exp.key}'...")
            for m_name in selected_models:
                out_folder = export_single_model(
                    exp=chosen_exp,
                    model_name=m_name,
                    include_gpr=include_gpr,
                    output_dir=output_dir,
                )
                exported_dirs.append(out_folder)
            break

        try:
            again = input("\nต้องการเลือก Export จากชุดข้อมูลอื่นเพิ่มไหม? (y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if again not in ("y", "yes"):
            break

    return exported_dirs


def run_cli_export(
    exp_map: Dict[str, ExperimentRecord],
    export_exp: str,
    export_models: str,
    include_gpr: bool,
    output_dir: Path,
) -> List[Path]:
    """Export requested models non-interactively via CLI flags."""
    if export_exp not in exp_map:
        print(
            f"[ERROR] ไม่พบชุดการทดลอง '{export_exp}' (ตัวเลือกที่รองรับ: {list(exp_map.keys())})",
            file=sys.stderr,
        )
        sys.exit(1)

    exp = exp_map[export_exp]
    assert exp.cv_df is not None
    ranked_names = exp.cv_df["Model"].tolist()

    raw = export_models.strip()
    if raw.lower() == "all":
        selected = ranked_names
    elif raw.lower() == "top3":
        selected = ranked_names[:3]
    else:
        # แยกด้วยคอมมานอกวงเล็บ เพื่อรองรับชื่อที่มีคอมมาในวงเล็บ เช่น "CatBoost (d=3, L2=15)"
        requested = [m.strip() for m in re.split(r",(?![^(]*\))", raw) if m.strip()]
        slug_to_name = {slugify_name(n): n for n in ranked_names}
        lower_to_name = {n.lower(): n for n in ranked_names}

        selected = []
        missing: List[str] = []
        for req in requested:
            if req in ranked_names:
                resolved = req
            elif req.lower() in lower_to_name:
                resolved = lower_to_name[req.lower()]
            elif slugify_name(req) in slug_to_name:
                resolved = slug_to_name[slugify_name(req)]
            elif req.lower() == "catboost" and any(n.startswith("CatBoost") for n in ranked_names):
                resolved = next(n for n in ranked_names if n.startswith("CatBoost"))
            else:
                missing.append(req)
                continue
            if resolved not in selected:
                selected.append(resolved)

        if missing:
            print(
                f"[ERROR] ไม่พบโมเดลที่ระบุใน --export-models: {missing}\n"
                f"โมเดลที่รองรับ: {ranked_names}",
                file=sys.stderr,
            )
            sys.exit(1)

    print("\n" + "=" * 80)
    print(f"6. NON-INTERACTIVE MODEL EXPORT [{export_exp}] -> {selected}")
    print("=" * 80)

    exported_dirs: List[Path] = []
    for m_name in selected:
        exported_dirs.append(
            export_single_model(
                exp=exp,
                model_name=m_name,
                include_gpr=include_gpr,
                output_dir=output_dir,
            )
        )
    return exported_dirs


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="5×5 Repeated K-Fold Benchmark + Interactive Model Exporter for EvalFat AI."
    )
    project_root = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--data",
        default=str(project_root / "student" / "Data" / "final_data.csv"),
        help="Path to final_data.csv (default: student/Data/final_data.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "benchmark_outputs"),
        help="Directory to save CSV tables, PNG chart, and exported models",
    )
    parser.add_argument(
        "--include-gpr",
        action="store_true",
        default=False,
        help="Include GaussianProcessRegressor (Dot+White) in the benchmark",
    )
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        default=False,
        help="Skip interactive export menu (use with --export-exp and --export-models)",
    )
    parser.add_argument(
        "--export-exp",
        default=None,
        help="Experiment key to export in non-interactive mode (e.g. vision4_cleaned)",
    )
    parser.add_argument(
        "--export-models",
        default=None,
        help="Comma-separated model names (or 'top3'/'all') to export in non-interactive mode",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"[ERROR] ไม่พบไฟล์ข้อมูล: {data_path}", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    if TARGET_COL not in df.columns:
        print(f"[ERROR] ไม่พบคอลัมน์เป้าหมาย '{TARGET_COL}' ในไฟล์ {data_path}", file=sys.stderr)
        sys.exit(1)

    all_features = [c for c in df.columns if c != TARGET_COL]
    for label, cols in [("Vision-5", VISION_5_FEATURES), ("Vision-4", VISION_4_FEATURES)]:
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f"[ERROR] ชุด {label} ขาดคอลัมน์: {missing}", file=sys.stderr)
            sys.exit(1)

    # 1. Diagnostics
    outlier_mask = run_diagnostics(df, all_features)
    df_cleaned = df.loc[~outlier_mask].reset_index(drop=True)

    # 2. Build models
    models = build_models(include_gpr=args.include_gpr)
    print(
        f"\nจำนวนโมเดลที่ทดสอบ: {len(models)} โมเดล "
        f"(CatBoost={'ON' if HAS_CATBOOST else 'OFF'}, GPR={'ON' if args.include_gpr else 'OFF'})"
    )

    # 3. Run all 5 experiments & save CSVs
    experiments: List[ExperimentRecord] = [
        ExperimentRecord(
            key="all12_full",
            title="All 12 Full",
            menu_note="",
            csv_filename="exp1_all12_full.csv",
            df=df,
            feature_cols=all_features,
            cleaned=False,
        ),
        ExperimentRecord(
            key="vision5_full",
            title="Vision-5 Full",
            menu_note="",
            csv_filename="exp2_vision5_full.csv",
            df=df,
            feature_cols=VISION_5_FEATURES,
            cleaned=False,
        ),
        ExperimentRecord(
            key="vision4_full",
            title="Vision-4 Full",
            menu_note="",
            csv_filename="exp3_vision4_full.csv",
            df=df,
            feature_cols=VISION_4_FEATURES,
            cleaned=False,
        ),
        ExperimentRecord(
            key="all12_cleaned",
            title="All 12 Cleaned",
            menu_note="",
            csv_filename="exp4_all12_cleaned.csv",
            df=df_cleaned,
            feature_cols=all_features,
            cleaned=True,
        ),
        ExperimentRecord(
            key="vision4_cleaned",
            title="Vision-4 Cleaned",
            menu_note="[แนะนำสำหรับใช้งานกับกล้อง 2 มุม]",
            csv_filename="exp5_vision4_cleaned.csv",
            df=df_cleaned,
            feature_cols=VISION_4_FEATURES,
            cleaned=True,
        ),
    ]

    exp_map: Dict[str, ExperimentRecord] = {}
    for exp in experiments:
        exp.cv_df = evaluate_models_cv(exp, models)
        exp.cv_df.to_csv(output_dir / exp.csv_filename, index=False)
        exp_map[exp.key] = exp

    # 4. Uncertainty Calibration
    unc_df = evaluate_uncertainty_oof(
        df,
        {"All 12 Features": all_features, "Vision-4": VISION_4_FEATURES},
    )
    unc_df.to_csv(output_dir / "uncertainty_calibration_oof.csv", index=False)

    # 5. Plot Comparison Chart (160 DPI)
    chart_path = output_dir / "model_benchmark_final_data.png"
    assert exp_map["all12_cleaned"].cv_df is not None
    assert exp_map["vision4_cleaned"].cv_df is not None
    plot_benchmark_comparison(
        df_all12=exp_map["all12_cleaned"].cv_df,
        df_vision4=exp_map["vision4_cleaned"].cv_df,
        output_path=chart_path,
    )

    print("\n" + "=" * 80)
    print(f"✅ บันทึกผล Benchmark และกราฟไว้ที่: {output_dir.resolve()}")
    print(f"   - กราฟเปรียบเทียบ: {chart_path.resolve()}")
    print("=" * 80)

    # เปิดรูปกราฟผลลัพธ์ขึ้นมาให้ดูก่อนเลือกโมเดล (เฉพาะโหมด Interactive บน macOS)
    if not args.no_interactive and sys.platform == "darwin":
        try:
            subprocess.run(["open", str(chart_path)], check=False)
        except Exception:
            pass

    # 6. Export (CLI non-interactive OR Interactive menu)
    exported_dirs: List[Path] = []
    if args.no_interactive:
        if args.export_exp and args.export_models:
            exported_dirs = run_cli_export(
                exp_map=exp_map,
                export_exp=args.export_exp,
                export_models=args.export_models,
                include_gpr=args.include_gpr,
                output_dir=output_dir,
            )
        elif args.export_exp or args.export_models:
            print(
                "[WARN] หากใช้ --no-interactive เพื่อ Export กรุณาระบุทั้ง --export-exp และ --export-models คู่กัน"
            )
    else:
        exported_dirs = run_interactive_export_menu(
            exp_map=exp_map,
            include_gpr=args.include_gpr,
            output_dir=output_dir,
            chart_path=chart_path,
        )

    print("\n" + "=" * 80)
    if exported_dirs:
        print(f"📦 สรุปโมเดลที่ Export ทั้งหมด ({len(exported_dirs)} โมเดล):")
        for d in exported_dirs:
            print(f"   - {d.resolve()}")
    else:
        print("จบการทำงาน (ไม่มีการ Export โมเดลเพิ่มเติมในรอบนี้)")
    print("=" * 80)


if __name__ == "__main__":
    main()
