"""
EvalFat AI — Phase 1: Train Whole-Body DXA % Body Fat Models on NHANES Cycle J
==============================================================================

รวมไฟล์ NHANES Cycle J ตัวจริง (`DXX_J.XPT`, `BMX_J.XPT`, `DEMO_J.XPT`) ด้วย `SEQN`
แล้วเทรนและประเมินโมเดล `BayesianRidge` (ใน `StandardScaler` Pipeline) ด้วย
5×5 Repeated K-Fold Cross-Validation แยก 2 ชุดฟีเจอร์:
  1. Zero-Input : ['Age', 'Sex', 'BMI', 'WHtR']
  2. Precision  : ['Age', 'Sex', 'BMI', 'Abdomen_cm', 'WHtR']

บันทึกโมเดลพร้อม Metadata และรัน Smoke Test (`return_std=True`, ตรวจ NaN) อัตโนมัติ

Usage:
------
.venv/bin/python train/train_bodyfat.py
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NHANES_DIR = PROJECT_ROOT / "student" / "Data" / "DXA" / "NHANES"
OUTPUT_DIR = PROJECT_ROOT / "benchmark_outputs" / "nhanes_dxa_models"

TARGET_COL = "DXDTOPF"
FEATURE_SETS: Dict[str, List[str]] = {
    "zero_input": ["Age", "Sex", "BMI", "WHtR"],
    "precision": ["Age", "Sex", "BMI", "Abdomen_cm", "WHtR"],
}


def load_and_clean_nhanes_j(nhanes_dir: Path = NHANES_DIR) -> pd.DataFrame:
    """Load Cycle J XPT files, inner-merge on SEQN, clean invalid rows, and engineer features."""
    dxx_path = nhanes_dir / "DXX_J.XPT"
    bmx_path = nhanes_dir / "BMX_J.XPT"
    demo_path = nhanes_dir / "DEMO_J.XPT"

    for p in (dxx_path, bmx_path, demo_path):
        if not p.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์ NHANES: {p}")
        head = p.read_bytes()[:32].decode("ascii", errors="replace")
        if not head.startswith("HEADER RECORD"):
            raise ValueError(f"ไฟล์ {p} ไม่ใช่ SAS XPORT ที่ถูกต้อง (header='{head}')")

    dxx = pd.read_sas(dxx_path, format="xport")
    bmx = pd.read_sas(bmx_path, format="xport")
    demo = pd.read_sas(demo_path, format="xport")

    merged = (
        dxx[["SEQN", "DXDTOPF"]]
        .merge(bmx[["SEQN", "BMXBMI", "BMXWAIST", "BMXHT", "BMXWT"]], on="SEQN", how="inner")
        .merge(demo[["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3"]], on="SEQN", how="inner")
    )

    n_raw = len(merged)
    df = merged.dropna().copy()

    # คัดกรองค่าทางกายวิภาคที่ผิดปกติ/เป็นไปไม่ได้
    valid_mask = (
        (df["DXDTOPF"] > 2.0)
        & (df["DXDTOPF"] < 75.0)
        & (df["BMXHT"] > 80.0)
        & (df["BMXWT"] > 15.0)
        & (df["BMXBMI"] > 10.0)
        & (df["BMXWAIST"] > 35.0)
        & (df["RIAGENDR"].isin([1.0, 2.0]))
    )
    df = df.loc[valid_mask].reset_index(drop=True)

    # สร้างคอลัมน์มาตรฐานสำหรับโมเดล
    df["Age"] = df["RIDAGEYR"].astype(np.float64)
    df["Sex"] = (df["RIAGENDR"] == 1.0).astype(np.float64)  # 1.0 = Male, 0.0 = Female
    df["BMI"] = df["BMXBMI"].astype(np.float64)
    df["Abdomen_cm"] = df["BMXWAIST"].astype(np.float64)
    df["WHtR"] = (df["BMXWAIST"] / df["BMXHT"]).astype(np.float64)
    df["Height_cm"] = df["BMXHT"].astype(np.float64)
    df["Weight_kg"] = df["BMXWT"].astype(np.float64)
    df["Is_Asian"] = (df["RIDRETH3"] == 6.0).astype(int)

    print("=" * 78)
    print("NHANES Cycle J (2017–2018) Whole-Body DXA Dataset Summary")
    print("=" * 78)
    print(f"  Merged SEQN rows  : {n_raw:,}")
    print(f"  Cleaned valid rows: {len(df):,}")
    print(
        f"  Sex breakdown     : Male (1)={int((df['Sex'] == 1).sum()):,} | "
        f"Female (0)={int((df['Sex'] == 0).sum()):,}"
    )
    print(
        f"  Asian (RIDRETH3=6): {int(df['Is_Asian'].sum()):,} "
        f"(Male={int(((df['Is_Asian'] == 1) & (df['Sex'] == 1)).sum())}, "
        f"Female={int(((df['Is_Asian'] == 1) & (df['Sex'] == 0)).sum())})"
    )
    print(f"  Age range         : {df['Age'].min():.0f} – {df['Age'].max():.0f} years")
    print(f"  DXDTOPF range     : {df['DXDTOPF'].min():.1f}% – {df['DXDTOPF'].max():.1f}% (mean={df['DXDTOPF'].mean():.2f}%)")
    return df


def _metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_5x5_cv_with_subgroups(
    df: pd.DataFrame,
    feature_cols: List[str],
) -> Dict[str, Any]:
    """Run 5×5 Repeated K-Fold CV and compute overall + subgroup metrics (Male, Female, Asian)."""
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[TARGET_COL].to_numpy(dtype=np.float64)
    is_male = df["Sex"].to_numpy() == 1.0
    is_female = df["Sex"].to_numpy() == 0.0
    is_asian = df["Is_Asian"].to_numpy() == 1

    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)

    buckets: Dict[str, Dict[str, List[float]]] = {
        k: {"mae": [], "rmse": [], "r2": []}
        for k in ("overall", "train", "male", "female", "asian")
    }

    for train_idx, test_idx in rkf.split(X):
        pipe = Pipeline([("scaler", StandardScaler()), ("model", BayesianRidge())])
        pipe.fit(X[train_idx], y[train_idx])

        pred_tr = pipe.predict(X[train_idx])
        pred_te = pipe.predict(X[test_idx])

        m_tr = _metrics_dict(y[train_idx], pred_tr)
        m_te = _metrics_dict(y[test_idx], pred_te)
        for metric_k in ("mae", "rmse", "r2"):
            buckets["train"][metric_k].append(m_tr[metric_k])
            buckets["overall"][metric_k].append(m_te[metric_k])

        for sub_name, sub_mask in [
            ("male", is_male[test_idx]),
            ("female", is_female[test_idx]),
            ("asian", is_asian[test_idx]),
        ]:
            if int(sub_mask.sum()) >= 5:
                m_sub = _metrics_dict(y[test_idx][sub_mask], pred_te[sub_mask])
                for metric_k in ("mae", "rmse", "r2"):
                    buckets[sub_name][metric_k].append(m_sub[metric_k])

    def _summarize(b: Dict[str, List[float]]) -> Dict[str, float]:
        return {
            "mae_mean": round(float(np.mean(b["mae"])), 4),
            "mae_sd": round(float(np.std(b["mae"], ddof=1)), 4),
            "rmse_mean": round(float(np.mean(b["rmse"])), 4),
            "rmse_sd": round(float(np.std(b["rmse"], ddof=1)), 4),
            "r2_mean": round(float(np.mean(b["r2"])), 4),
        }

    overall = _summarize(buckets["overall"])
    train_s = _summarize(buckets["train"])
    overfit_gap = round(overall["rmse_mean"] - train_s["rmse_mean"], 4)

    # 5-Fold Out-of-Fold Uncertainty Calibration (PICP_68, PICP_95)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.zeros(len(df), dtype=np.float64)
    oof_std = np.zeros(len(df), dtype=np.float64)
    for tr_i, te_i in kf.split(X):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_i])
        X_te = scaler.transform(X[te_i])
        br = BayesianRidge()
        br.fit(X_tr, y[tr_i])
        p, s = br.predict(X_te, return_std=True)
        oof_pred[te_i] = p
        oof_std[te_i] = s

    abs_err = np.abs(y - oof_pred)
    uncertainty = {
        "mean_std": round(float(np.mean(oof_std)), 4),
        "picp_68_pct": round(float(np.mean(abs_err <= 1.0 * oof_std) * 100.0), 2),
        "picp_95_pct": round(float(np.mean(abs_err <= 1.96 * oof_std) * 100.0), 2),
    }

    return {
        "overall": overall,
        "train_rmse": train_s["rmse_mean"],
        "overfit_gap": overfit_gap,
        "subgroups": {
            "male": _summarize(buckets["male"]),
            "female": _summarize(buckets["female"]),
            "asian": _summarize(buckets["asian"]),
        },
        "uncertainty_oof": uncertainty,
    }


def predict_pipeline_with_std(pipe: Pipeline, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Safely predict `(mean, std)` from a StandardScaler + BayesianRidge Pipeline."""
    X_trans = pipe[:-1].transform(X)
    pred, std = pipe[-1].predict(X_trans, return_std=True)
    return np.asarray(pred, dtype=np.float64), np.asarray(std, dtype=np.float64)


def run_smoke_test(model_dir: Path, df_sample: pd.DataFrame) -> None:
    """Reload saved model + config and verify zero NaNs, exact shape, and working return_std."""
    cfg = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
    pipe: Pipeline = joblib.load(model_dir / cfg["model_file"])
    cols: List[str] = cfg["features"]

    # ทดสอบ 3 ตัวอย่าง: ชาย 1, หญิง 1, เอเชีย 1
    samples = pd.concat(
        [
            df_sample[df_sample["Sex"] == 1.0].iloc[:1],
            df_sample[df_sample["Sex"] == 0.0].iloc[:1],
            df_sample[df_sample["Is_Asian"] == 1].iloc[:1],
        ],
        ignore_index=True,
    )
    X_test = samples[cols].to_numpy(dtype=np.float64)
    y_true = samples[TARGET_COL].to_numpy(dtype=np.float64)

    preds, stds = predict_pipeline_with_std(pipe, X_test)
    assert preds.shape == (len(samples),), f"Unexpected pred shape: {preds.shape}"
    assert stds.shape == (len(samples),), f"Unexpected std shape: {stds.shape}"
    assert not np.isnan(preds).any(), "NaN found in predictions!"
    assert not np.isnan(stds).any(), "NaN found in std!"
    assert np.all(stds > 0), f"Non-positive std found: {stds}"
    assert np.all((preds > 0) & (preds < 80)), f"Unrealistic predictions: {preds}"

    print(f"  ✅ Smoke Test PASSED [{model_dir.name}] ({len(cols)} features, return_std=True):")
    labels = ["Male", "Female", "Asian"]
    for lbl, p, s, yt in zip(labels, preds, stds, y_true):
        print(f"     - {lbl:<6}: Predicted = {p:.2f}% ± {s:.2f}% | Actual DXA = {yt:.2f}%")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_clean_nhanes_j(NHANES_DIR)

    clean_csv = OUTPUT_DIR / "nhanes_j_dxa_clean.csv"
    df.to_csv(clean_csv, index=False)

    summary_rows: List[Dict[str, Any]] = []
    full_report: Dict[str, Any] = {
        "dataset": "NHANES Cycle J (2017–2018) Whole-Body DXA",
        "n_samples": int(len(df)),
        "sklearn_version": sklearn.__version__,
        "models": {},
    }

    for mode_key, feat_cols in FEATURE_SETS.items():
        print("\n" + "=" * 78)
        print(f"Training & Evaluating BayesianRidge [{mode_key}] -> {feat_cols}")
        print("=" * 78)

        eval_res = evaluate_5x5_cv_with_subgroups(df, feat_cols)

        # Refit final model on 100% of cleaned NHANES Cycle J data
        X_full = df[feat_cols].to_numpy(dtype=np.float64)
        y_full = df[TARGET_COL].to_numpy(dtype=np.float64)
        final_pipe = Pipeline([("scaler", StandardScaler()), ("model", BayesianRidge())])
        final_pipe.fit(X_full, y_full)

        mode_dir = OUTPUT_DIR / mode_key
        mode_dir.mkdir(parents=True, exist_ok=True)
        model_path = mode_dir / "model.joblib"
        joblib.dump(final_pipe, model_path)

        feature_stats = {
            c: {
                "min": round(float(df[c].min()), 4),
                "median": round(float(df[c].median()), 4),
                "max": round(float(df[c].max()), 4),
            }
            for c in feat_cols
        }

        config = {
            "model_name": f"BayesianRidge_NHANES_J_{mode_key}",
            "mode": mode_key,
            "model_format": "joblib",
            "model_file": "model.joblib",
            "target": TARGET_COL,
            "features": feat_cols,
            "feature_columns": feat_cols,
            "sex_encoding": {"male": 1.0, "female": 0.0},
            "supports_return_std": True,
            "cv_rmse": eval_res["overall"]["rmse_mean"],
            "cv_mae": eval_res["overall"]["mae_mean"],
            "cv_r2": eval_res["overall"]["r2_mean"],
            "train_rmse": eval_res["train_rmse"],
            "overfit_gap": eval_res["overfit_gap"],
            "fallback_uncertainty_std": eval_res["overall"]["rmse_mean"],
            "subgroup_metrics": eval_res["subgroups"],
            "uncertainty_oof": eval_res["uncertainty_oof"],
            "feature_stats": feature_stats,
            "n_samples": int(len(df)),
            "sklearn_version": sklearn.__version__,
            "dataset_scope_note": "Trained on CDC NHANES 2017–2018 Whole-Body DXA (Male & Female, age 8–59, incl. Asian n=559)",
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(mode_dir / "model_config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

        full_report["models"][mode_key] = config

        # Print summary table for Overall, Male, Female, Asian
        table_rows = [
            {
                "Mode": mode_key,
                "Group": "Overall (All)",
                "RMSE": eval_res["overall"]["rmse_mean"],
                "MAE": eval_res["overall"]["mae_mean"],
                "R2": eval_res["overall"]["r2_mean"],
                "Train_RMSE": eval_res["train_rmse"],
                "Overfit_Gap": eval_res["overfit_gap"],
            }
        ]
        for grp_key, grp_label in [
            ("male", "Male (RIAGENDR=1)"),
            ("female", "Female (RIAGENDR=2)"),
            ("asian", "Asian (RIDRETH3=6)"),
        ]:
            g = eval_res["subgroups"][grp_key]
            table_rows.append(
                {
                    "Mode": mode_key,
                    "Group": grp_label,
                    "RMSE": g["rmse_mean"],
                    "MAE": g["mae_mean"],
                    "R2": g["r2_mean"],
                    "Train_RMSE": None,
                    "Overfit_Gap": None,
                }
            )
        summary_rows.extend(table_rows)
        print(pd.DataFrame(table_rows).to_string(index=False))
        print(
            f"  5-Fold OOF Uncertainty: mean_std={eval_res['uncertainty_oof']['mean_std']:.3f}% | "
            f"PICP_68={eval_res['uncertainty_oof']['picp_68_pct']:.2f}% | "
            f"PICP_95={eval_res['uncertainty_oof']['picp_95_pct']:.2f}%"
        )

        # Smoke test reload & predict with return_std=True
        run_smoke_test(mode_dir, df)

    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "nhanes_dxa_cv_report.csv", index=False)
    with open(OUTPUT_DIR / "nhanes_dxa_cv_report.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print(f"🎉 Phase 1 Complete! Saved models & reports to: {OUTPUT_DIR}")
    print("=" * 78)


if __name__ == "__main__":
    main()
