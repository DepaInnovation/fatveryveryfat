from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import shutil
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
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NHANES_DIR = PROJECT_ROOT / "student" / "Data" / "DXA" / "NHANES"
OUTPUT_DIR = PROJECT_ROOT / "benchmark_outputs" / "nhanes_dxa_models"
ACTIVE_MODEL_DIR = (
    PROJECT_ROOT / "benchmark_outputs" / "exported_models" / "vision4_cleaned" / "bayesianridge"
)

TARGET_COL = "DXDTOPF"

ZERO_INPUT_FEATURES: List[str] = [
    "Age",
    "Sex",
    "BMI",
    "WHtR",
    "inv_BMI",
    "inv_WHtR",
    "log_BMI",
    "log_WHtR",
    "log_Age",
    "RFM",
    "BMI_x_WHtR",
    "BMI_div_WHtR",
]

PRECISION_FEATURES: List[str] = [
    "Age",
    "Sex",
    "BMI",
    "WHtR",
    "Height_cm",
    "Weight_kg",
    "Abdomen_cm",
    "Hip_cm",
    "Biceps_cm",
    "WHR",
    "Hip_to_H",
    "Biceps_to_H",
    "Is_Asian",
    "inv_BMI",
    "inv_WHtR",
    "log_BMI",
    "log_WHtR",
    "log_Age",
]


def _load_cycle(
    nhanes_dir: Path,
    dxx_name: str,
    bmx_name: str,
    demo_name: str,
    cycle_label: str,
) -> pd.DataFrame:
    dxx_path = nhanes_dir / dxx_name
    bmx_path = nhanes_dir / bmx_name
    demo_path = nhanes_dir / demo_name

    for p in (dxx_path, bmx_path, demo_path):
        if not p.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์ NHANES: {p}")
        head = p.read_bytes()[:32].decode("ascii", errors="replace")
        if not head.startswith("HEADER RECORD"):
            raise ValueError(f"ไฟล์ {p} ไม่ใช่ SAS XPORT ที่ถูกต้อง")

    dxx = pd.read_sas(dxx_path, format="xport")
    bmx = pd.read_sas(bmx_path, format="xport")
    demo = pd.read_sas(demo_path, format="xport")

    bmx_cols = [c for c in ["SEQN", "BMXBMI", "BMXWAIST", "BMXHT", "BMXWT", "BMXHIP", "BMXARMC"] if c in bmx.columns]
    merged = (
        dxx[["SEQN", "DXDTOPF"]]
        .merge(bmx[bmx_cols], on="SEQN", how="inner")
        .merge(demo[["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3"]], on="SEQN", how="inner")
    )
    merged["Cycle"] = cycle_label
    return merged


def _engineer_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Age"] = out["RIDAGEYR"].astype(np.float64)
    out["Sex"] = (out["RIAGENDR"] == 1.0).astype(np.float64)
    out["BMI"] = out["BMXBMI"].astype(np.float64)
    out["Height_cm"] = out["BMXHT"].astype(np.float64)
    out["Weight_kg"] = out["BMXWT"].astype(np.float64)
    out["Abdomen_cm"] = out["BMXWAIST"].astype(np.float64)
    out["WHtR"] = out["Abdomen_cm"] / out["Height_cm"]
    out["Is_Asian"] = (out["RIDRETH3"] == 6.0).astype(np.float64)

    out["inv_BMI"] = 1.0 / out["BMI"]
    out["inv_WHtR"] = 1.0 / out["WHtR"]
    out["log_BMI"] = np.log(out["BMI"])
    out["log_WHtR"] = np.log(out["WHtR"])
    out["log_Age"] = np.log(out["Age"])
    out["RFM"] = 64.0 - 20.0 * (1.0 / out["WHtR"]) + 12.0 * (1.0 - out["Sex"])
    out["BMI_x_WHtR"] = out["BMI"] * out["WHtR"]
    out["BMI_div_WHtR"] = out["BMI"] / out["WHtR"]

    if "BMXHIP" in out.columns:
        out["Hip_cm"] = out["BMXHIP"].astype(np.float64)
        out["WHR"] = out["Abdomen_cm"] / out["Hip_cm"]
        out["Hip_to_H"] = out["Hip_cm"] / out["Height_cm"]
    if "BMXARMC" in out.columns:
        out["Biceps_cm"] = out["BMXARMC"].astype(np.float64)
        out["Biceps_to_H"] = out["Biceps_cm"] / out["Height_cm"]
    return out


def load_datasets(nhanes_dir: Path = NHANES_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    g = _load_cycle(nhanes_dir, "DXX_G.xpt", "BMX_G.xpt", "DEMO_G.xpt", "G_2011_2012")
    j = _load_cycle(nhanes_dir, "DXX_J.XPT", "BMX_J.XPT", "DEMO_J.XPT", "J_2017_2018")

    gj = pd.concat([g, j], ignore_index=True).drop_duplicates(subset=["SEQN"])
    base_req = ["DXDTOPF", "RIDAGEYR", "RIAGENDR", "BMXBMI", "BMXWAIST", "BMXHT", "BMXWT"]
    df_gj = gj.dropna(subset=base_req).copy()
    valid_gj = (
        (df_gj["DXDTOPF"] > 2.0)
        & (df_gj["DXDTOPF"] < 75.0)
        & (df_gj["BMXHT"] > 80.0)
        & (df_gj["BMXWT"] > 15.0)
        & (df_gj["BMXBMI"] > 10.0)
        & (df_gj["BMXWAIST"] > 35.0)
        & (df_gj["RIAGENDR"].isin([1.0, 2.0]))
    )
    df_gj = _engineer_columns(df_gj.loc[valid_gj].reset_index(drop=True))

    prec_req = base_req + ["BMXHIP", "BMXARMC"]
    df_j_prec = j.dropna(subset=prec_req).copy()
    valid_j = (
        (df_j_prec["DXDTOPF"] > 2.0)
        & (df_j_prec["DXDTOPF"] < 75.0)
        & (df_j_prec["BMXHT"] > 80.0)
        & (df_j_prec["BMXWT"] > 15.0)
        & (df_j_prec["BMXBMI"] > 10.0)
        & (df_j_prec["BMXWAIST"] > 35.0)
        & (df_j_prec["BMXHIP"] > 40.0)
        & (df_j_prec["BMXARMC"] > 10.0)
        & (df_j_prec["RIAGENDR"].isin([1.0, 2.0]))
    )
    df_j_prec = _engineer_columns(df_j_prec.loc[valid_j].reset_index(drop=True))
    return df_gj, df_j_prec


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("model", BayesianRidge()),
    ])


def predict_pipeline_with_std(pipe: Pipeline, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    X_trans = pipe[:-1].transform(X)
    preds, stds = pipe[-1].predict(X_trans, return_std=True)
    return np.asarray(preds, dtype=np.float64), np.asarray(stds, dtype=np.float64)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_5x5_cv(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Any]:
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[TARGET_COL].to_numpy(dtype=np.float64)
    is_male = df["Sex"].to_numpy() == 1.0
    is_female = df["Sex"].to_numpy() == 0.0
    is_asian = df["Is_Asian"].to_numpy() == 1.0

    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    buckets: Dict[str, Dict[str, List[float]]] = {
        k: {"mae": [], "rmse": [], "r2": []}
        for k in ("overall", "train", "male", "female", "asian")
    }

    for tr_idx, te_idx in rkf.split(X):
        pipe = build_pipeline()
        pipe.fit(X[tr_idx], y[tr_idx])
        pred_tr = pipe.predict(X[tr_idx])
        pred_te = pipe.predict(X[te_idx])

        for m, v in _metrics(y[tr_idx], pred_tr).items():
            buckets["train"][m].append(v)
        for m, v in _metrics(y[te_idx], pred_te).items():
            buckets["overall"][m].append(v)

        for grp, mask in (("male", is_male[te_idx]), ("female", is_female[te_idx]), ("asian", is_asian[te_idx])):
            if mask.sum() >= 5:
                for m, v in _metrics(y[te_idx][mask], pred_te[mask]).items():
                    buckets[grp][m].append(v)

    def _agg(d: Dict[str, List[float]]) -> Dict[str, float]:
        return {
            "mae_mean": round(float(np.mean(d["mae"])), 4),
            "mae_sd": round(float(np.std(d["mae"])), 4),
            "rmse_mean": round(float(np.mean(d["rmse"])), 4),
            "rmse_sd": round(float(np.std(d["rmse"])), 4),
            "r2_mean": round(float(np.mean(d["r2"])), 4),
            "r2_sd": round(float(np.std(d["r2"])), 4),
        }

    overall = _agg(buckets["overall"])
    train_agg = _agg(buckets["train"])
    overfit_gap = round(overall["rmse_mean"] - train_agg["rmse_mean"], 4)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.zeros_like(y)
    oof_std = np.zeros_like(y)
    for tr_idx, te_idx in kf.split(X):
        pipe = build_pipeline()
        pipe.fit(X[tr_idx], y[tr_idx])
        p, s = predict_pipeline_with_std(pipe, X[te_idx])
        oof_pred[te_idx] = p
        oof_std[te_idx] = s

    picp_68 = float(np.mean(np.abs(y - oof_pred) <= 1.0 * oof_std) * 100.0)
    picp_95 = float(np.mean(np.abs(y - oof_pred) <= 1.96 * oof_std) * 100.0)

    return {
        "overall": overall,
        "train_rmse": train_agg["rmse_mean"],
        "overfit_gap": overfit_gap,
        "subgroups": {
            "male": _agg(buckets["male"]),
            "female": _agg(buckets["female"]),
            "asian": _agg(buckets["asian"]),
        },
        "uncertainty_oof": {
            "mean_std": round(float(np.mean(oof_std)), 4),
            "picp_68_pct": round(picp_68, 2),
            "picp_95_pct": round(picp_95, 2),
        },
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_gj, df_j_prec = load_datasets(NHANES_DIR)

    df_gj.to_csv(OUTPUT_DIR / "nhanes_j_dxa_clean.csv", index=False)
    df_j_prec.to_csv(OUTPUT_DIR / "nhanes_j_precision_clean.csv", index=False)

    specs = [
        (
            "zero_input",
            df_gj,
            ZERO_INPUT_FEATURES,
            "BayesianRidge_Poly2_NHANES_GJ_zero_input",
            "Trained on CDC NHANES 2011–2012 (G) + 2017–2018 (J) Whole-Body DXA (Male & Female, age 8–59, n=8,093, incl. Asian n=1,169)",
        ),
        (
            "precision",
            df_j_prec,
            PRECISION_FEATURES,
            "BayesianRidge_Poly2_NHANES_J_precision",
            "Trained on CDC NHANES 2017–2018 (J) Whole-Body DXA with Hip & Biceps (Male & Female, age 8–59, n=3,051, incl. Asian n=518)",
        ),
    ]

    summary_rows: List[Dict[str, Any]] = []
    full_report: Dict[str, Any] = {
        "sklearn_version": sklearn.__version__,
        "models": {},
    }

    for mode_key, df_use, feat_cols, model_name, scope_note in specs:
        print("\n" + "=" * 78)
        print(f"Training {model_name} (n={len(df_use):,}, {len(feat_cols)} features + Poly2)")
        print("=" * 78)

        eval_res = evaluate_5x5_cv(df_use, feat_cols)
        X_full = df_use[feat_cols].to_numpy(dtype=np.float64)
        y_full = df_use[TARGET_COL].to_numpy(dtype=np.float64)

        pipe = build_pipeline()
        pipe.fit(X_full, y_full)

        mode_dir = OUTPUT_DIR / mode_key
        mode_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, mode_dir / "model.joblib")

        base_stat_cols = [c for c in ["Age", "Sex", "BMI", "WHtR", "Height_cm", "Weight_kg", "Abdomen_cm", "Hip_cm", "Biceps_cm", "WHR"] if c in df_use.columns]
        feature_stats = {
            c: {
                "min": round(float(df_use[c].min()), 4),
                "median": round(float(df_use[c].median()), 4),
                "max": round(float(df_use[c].max()), 4),
            }
            for c in base_stat_cols
        }

        cfg = {
            "model_name": model_name,
            "mode": mode_key,
            "experiment_key": f"nhanes_dxa_poly2_{mode_key}",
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
            "cv_metrics": {
                "mae_mean": eval_res["overall"]["mae_mean"],
                "rmse_mean": eval_res["overall"]["rmse_mean"],
                "r2_mean": eval_res["overall"]["r2_mean"],
            },
            "train_rmse": eval_res["train_rmse"],
            "overfit_gap": eval_res["overfit_gap"],
            "fallback_uncertainty_std": eval_res["overall"]["rmse_mean"],
            "subgroup_metrics": eval_res["subgroups"],
            "uncertainty_oof": eval_res["uncertainty_oof"],
            "feature_stats": feature_stats,
            "n_samples": int(len(df_use)),
            "sklearn_version": sklearn.__version__,
            "dataset_scope_note": scope_note,
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }
        (mode_dir / "model_config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        ov = eval_res["overall"]
        sg = eval_res["subgroups"]
        unc = eval_res["uncertainty_oof"]
        print(
            f"  Overall (5x5 CV): R² = {ov['r2_mean']:.4f} ({ov['r2_mean']*100:.2f}%) | "
            f"RMSE = {ov['rmse_mean']:.3f}% | MAE = {ov['mae_mean']:.3f}% | Gap = {eval_res['overfit_gap']:+.4f}"
        )
        print(
            f"  Asian Subgroup  : R² = {sg['asian']['r2_mean']:.4f} ({sg['asian']['r2_mean']*100:.2f}%) | "
            f"RMSE = {sg['asian']['rmse_mean']:.3f}% | MAE = {sg['asian']['mae_mean']:.3f}%"
        )
        print(
            f"  OOF Uncertainty : mean_std = {unc['mean_std']:.3f}% | "
            f"PICP_68 = {unc['picp_68_pct']:.2f}% | PICP_95 = {unc['picp_95_pct']:.2f}%"
        )

        summary_rows.append({
            "Mode": mode_key,
            "Samples": len(df_use),
            "R2": ov["r2_mean"],
            "RMSE": ov["rmse_mean"],
            "MAE": ov["mae_mean"],
            "Overfit_Gap": eval_res["overfit_gap"],
            "Asian_R2": sg["asian"]["r2_mean"],
            "Asian_RMSE": sg["asian"]["rmse_mean"],
            "PICP_95": unc["picp_95_pct"],
        })
        full_report["models"][mode_key] = cfg

    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "nhanes_dxa_cv_report.csv", index=False)
    (OUTPUT_DIR / "nhanes_dxa_cv_report.json").write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ACTIVE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUTPUT_DIR / "precision" / "model.joblib", ACTIVE_MODEL_DIR / "model(new).joblib")
    active_cfg = dict(full_report["models"]["precision"])
    active_cfg["model_file"] = "model(new).joblib"
    (ACTIVE_MODEL_DIR / "model_config(new).json").write_text(
        json.dumps(active_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n✅ Active precision model installed: {ACTIVE_MODEL_DIR / 'model(new).joblib'}")


if __name__ == "__main__":
    main()
