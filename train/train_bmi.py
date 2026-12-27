"""
EvalFat AI — Phase 2: Train BMI_body Model & Evaluate Dual-Branch Late Fusion
=============================================================================

1. เทรนและเปรียบเทียบโมเดลสายที่ 1 (`BMI_body`) บนชุดข้อมูลจริง:
   - `student/Data/VisualBMI/extracted_visualbmi_features.csv` (n=5,837, GroupKFold by `person_id`)
   - `student/Data/2DIm2BMI/Train/Image_train.csv` + `Test/Image_test.csv` (n=2,954)
2. บันทึกโมเดล `BMI_body` ที่ดีที่สุดพร้อม Metadata (`cv_mse`, `cv_rmse`, `cv_mae`, `cv_r2`)
   ลง `benchmark_outputs/bmi_dual_branch/bmi_body/`
3. ตรวจสอบสถานะสายที่ 2 (`face-to-bmi-vit` ที่ `models/face_to_bmi_vit.pth`):
   - หากมีไฟล์ Weight จริง: ประเมิน `BMI_face` และคำนวณ Inverse-Variance Late Fusion เทียบ
     Body-only vs Face-only vs Fused บนชุดเดียวกัน
   - หากยังไม่มีไฟล์ Weight: แจ้งตรงๆ พร้อมคำสั่งโหลด/เทรน (ไม่สุ่มค่าหลอกเด็ดขาด)
4. รัน Smoke Test ตรวจสอบ Quality Gate & Fallback บนภาพจริงจาก `Front-Side/`

Usage:
------
.venv/bin/python train/train_bmi.py
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from process.bmi_fusion import (
    BMI_BODY_FEATURE_COLUMNS,
    DEFAULT_FACE_VIT_WEIGHTS,
    BodyBMIEstimator,
    FaceToBMIViTEstimator,
    compute_inverse_variance_weights,
    estimate_bmi_dual_branch,
)
from process.core import _UnifiedPoseDetector, analyze_single_view, load_image_with_exif

VISUALBMI_CSV = PROJECT_ROOT / "student" / "Data" / "VisualBMI" / "extracted_visualbmi_features.csv"
TWODIM_TRAIN_CSV = PROJECT_ROOT / "student" / "Data" / "2DIm2BMI" / "Train" / "Image_train.csv"
TWODIM_TEST_CSV = PROJECT_ROOT / "student" / "Data" / "2DIm2BMI" / "Test" / "Image_test.csv"
OUTPUT_DIR = PROJECT_ROOT / "benchmark_outputs" / "bmi_dual_branch"


def benchmark_visualbmi_body_models(df: pd.DataFrame) -> Tuple[str, Any, pd.DataFrame, np.ndarray]:
    """Evaluate BMI_body candidate models with 5-Fold GroupKFold by `person_id`."""
    df_clean = df.copy()
    df_clean["is_female"] = df_clean["is_female"].astype(float)
    df_clean = df_clean.dropna(subset=BMI_BODY_FEATURE_COLUMNS + ["BMI", "person_id"]).reset_index(drop=True)
    # ตัดค่า BMI สุดขั้วที่เป็น outlier ผิดปกติ
    df_clean = df_clean[(df_clean["BMI"] >= 12.0) & (df_clean["BMI"] <= 65.0)].reset_index(drop=True)

    X = df_clean[BMI_BODY_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df_clean["BMI"].to_numpy(dtype=np.float64)
    groups = df_clean["person_id"].astype(str).to_numpy()

    candidates: Dict[str, Any] = {
        "BayesianRidge": Pipeline([("scaler", StandardScaler()), ("model", BayesianRidge())]),
        "RidgeCV": Pipeline(
            [("scaler", StandardScaler()), ("model", RidgeCV(alphas=np.logspace(-2, 3, 25)))]
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=200, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.04, max_depth=5, l2_regularization=5.0, random_state=42
        ),
    }

    gkf = GroupKFold(n_splits=5)
    rows: List[Dict[str, Any]] = []
    oof_preds_map: Dict[str, np.ndarray] = {}

    for name, est in candidates.items():
        oof_pred = np.zeros(len(df_clean), dtype=np.float64)
        for tr_idx, te_idx in gkf.split(X, y, groups):
            est_clone = sklearn.base.clone(est)
            est_clone.fit(X[tr_idx], y[tr_idx])
            oof_pred[te_idx] = est_clone.predict(X[te_idx])

        mse = float(mean_squared_error(y, oof_pred))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y, oof_pred))
        r2 = float(r2_score(y, oof_pred))
        oof_preds_map[name] = oof_pred
        rows.append(
            {
                "Model": name,
                "n_samples": len(df_clean),
                "n_persons": int(df_clean["person_id"].nunique()),
                "CV_MAE": round(mae, 4),
                "CV_RMSE": round(rmse, 4),
                "CV_MSE": round(mse, 4),
                "CV_R2": round(r2, 4),
            }
        )

    res_df = pd.DataFrame(rows).sort_values("CV_RMSE", ascending=True).reset_index(drop=True)
    best_name = str(res_df.iloc[0]["Model"])
    best_est = sklearn.base.clone(candidates[best_name])
    best_est.fit(X, y)

    return best_name, best_est, res_df, oof_preds_map[best_name]


def benchmark_2dim2bmi_secondary() -> Dict[str, Any]:
    """Secondary benchmark on `2DIm2BMI` Train/Test split (no raw images, tabular 2D ratios)."""
    tr = pd.read_csv(TWODIM_TRAIN_CSV, header=None)
    te = pd.read_csv(TWODIM_TEST_CSV, header=None)

    # Col 1 = BMI, Col 2..25 = 2D geometric/sex/age features (excluding Col 26-27 height/weight to keep Zero-Input)
    feat_idx = list(range(2, 26))
    X_tr = (
        tr.iloc[:, feat_idx]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(-1e6, 1e6)
        .to_numpy(dtype=np.float64)
    )
    y_tr = pd.to_numeric(tr.iloc[:, 1], errors="coerce").to_numpy(dtype=np.float64)
    X_te = (
        te.iloc[:, feat_idx]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(-1e6, 1e6)
        .to_numpy(dtype=np.float64)
    )
    y_te = pd.to_numeric(te.iloc[:, 1], errors="coerce").to_numpy(dtype=np.float64)

    mask_tr = np.isfinite(y_tr) & (y_tr >= 12.0) & (y_tr <= 65.0)
    mask_te = np.isfinite(y_te) & (y_te >= 12.0) & (y_te <= 65.0)
    X_tr, y_tr = X_tr[mask_tr], y_tr[mask_tr]
    X_te, y_te = X_te[mask_te], y_te[mask_te]

    est = ExtraTreesRegressor(n_estimators=200, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=1)
    est.fit(X_tr, y_tr)
    pred_te = est.predict(X_te)

    return {
        "dataset": "2DIm2BMI (Train -> Test, Zero-Input cols 2..25)",
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "test_mae": round(float(mean_absolute_error(y_te, pred_te)), 4),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_te, pred_te))), 4),
        "test_r2": round(float(r2_score(y_te, pred_te)), 4),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    body_dir = OUTPUT_DIR / "bmi_body"
    body_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train & evaluate Branch 1 (BMI_body) on VisualBMI
    print("=" * 78)
    print("Phase 2 — Branch 1: BMI_body Training on VisualBMI (5-Fold GroupKFold)")
    print("=" * 78)
    df_vb = pd.read_csv(VISUALBMI_CSV)
    best_name, best_model, vb_res_df, _ = benchmark_visualbmi_body_models(df_vb)
    print(vb_res_df.to_string(index=False))

    best_row = vb_res_df.iloc[0]
    joblib.dump(best_model, body_dir / "model.joblib")
    body_cfg = {
        "model_name": f"BMI_body_{best_name}",
        "model_format": "joblib",
        "model_file": "model.joblib",
        "dataset": "student/Data/VisualBMI/extracted_visualbmi_features.csv",
        "cv_strategy": "5-Fold GroupKFold by person_id",
        "features": BMI_BODY_FEATURE_COLUMNS,
        "cv_mae": float(best_row["CV_MAE"]),
        "cv_rmse": float(best_row["CV_RMSE"]),
        "cv_mse": float(best_row["CV_MSE"]),
        "cv_r2": float(best_row["CV_R2"]),
        "n_samples": int(best_row["n_samples"]),
        "n_persons": int(best_row["n_persons"]),
        "sklearn_version": sklearn.__version__,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    (body_dir / "model_config.json").write_text(
        json.dumps(body_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    vb_res_df.to_csv(OUTPUT_DIR / "bmi_body_visualbmi_cv.csv", index=False)

    # Secondary check on 2DIm2BMI
    twodim_summary = benchmark_2dim2bmi_secondary()
    print("\n--- Secondary Benchmark: 2DIm2BMI (Train -> Test) ---")
    print(json.dumps(twodim_summary, ensure_ascii=False, indent=2))

    # 2. Check Branch 2 (face-to-bmi-vit) & Late Fusion Table
    print("\n" + "=" * 78)
    print("Phase 2 — Branch 2 (face-to-bmi-vit) & Inverse-Variance Late Fusion Check")
    print("=" * 78)
    face_est = FaceToBMIViTEstimator(weights_path=DEFAULT_FACE_VIT_WEIGHTS)

    comparison_rows = [
        {
            "Branch": "1) Body-only (BMI_body, VisualBMI GroupKFold)",
            "MAE": float(best_row["CV_MAE"]),
            "RMSE": float(best_row["CV_RMSE"]),
            "R2": float(best_row["CV_R2"]),
            "Status": "TRAINED & READY",
        },
        {
            "Branch": "2) Face-only (face-to-bmi-vit)",
            "MAE": None,
            "RMSE": None,
            "R2": None,
            "Status": "READY" if face_est.available else "MISSING PRETRAINED WEIGHTS (No Mock)",
        },
        {
            "Branch": "3) Dual-Branch Late Fusion (Bates & Granger)",
            "MAE": None,
            "RMSE": None,
            "R2": None,
            "Status": "ACTIVE" if face_est.available else "AUTO-FALLBACK -> Body-only (w_body=1.0)",
        },
    ]
    comp_df = pd.DataFrame(comparison_rows)
    print(comp_df.to_string(index=False))
    comp_df.to_csv(OUTPUT_DIR / "bmi_fusion_comparison.csv", index=False)

    if not face_est.available:
        print(f"\n⚠️ [HONEST NOTICE] {face_est.unavailable_reason}")
        print(
            "   ขั้นตอนติดตั้ง Weight จริงของ face-to-bmi-vit:\n"
            "   1. git clone https://github.com/liujie-zheng/face-to-bmi-vit.git\n"
            "   2. ดาวน์โหลดไฟล์ pretrained `.pth` (หรือเทรนบนภาพใบหน้าตาม README ของ repo นั้น)\n"
            f"   3. นำไฟล์ weight มาวางที่: {DEFAULT_FACE_VIT_WEIGHTS}\n"
            "   4. รัน `train/train_bmi.py` ซ้ำเพื่อคำนวณ MSE_face และน้ำหนัก Late Fusion จริง"
        )

    # Verify Inverse-Variance formula mathematically
    w_b, w_f = compute_inverse_variance_weights(mse_body=float(best_row["CV_MSE"]), mse_face=12.25)
    assert abs((w_b + w_f) - 1.0) < 1e-9
    print(f"\n✅ Inverse-Variance Weight Formula Check (example MSE_face=12.25): w_body={w_b:.4f}, w_face={w_f:.4f}")

    # 3. Smoke Test on a real photo (verify Quality Gate, Auto Face Crop, Fallback, Zero NaN)
    sample_front = PROJECT_ROOT / "Front-Side" / "D003-1.jpg"
    if sample_front.is_file():
        print("\n" + "=" * 78)
        print(f"Phase 2 — Smoke Test on Real Photo: {sample_front.name}")
        print("=" * 78)
        img_rgb = load_image_with_exif(sample_front)
        with _UnifiedPoseDetector(model_complexity=2, min_detection_confidence=0.65) as det:
            front_res = analyze_single_view(img_rgb, user_height_cm=None, view_name="front", pose_detector=det)

        fusion_out = estimate_bmi_dual_branch(
            front_image_rgb=img_rgb,
            all_landmarks_px=front_res.all_landmarks_px,
            height_px=front_res.height_px,
            is_female=False,
            w_front_px=front_res.waist.width_px,
            mask_area_px=float(front_res.binary_mask.sum()),
            body_estimator=BodyBMIEstimator(body_dir),
            face_estimator=face_est,
        )
        assert fusion_out["status"] == "success", f"Smoke test failed: {fusion_out}"
        assert fusion_out["bmi_fused"] is not None and not np.isnan(fusion_out["bmi_fused"])
        assert fusion_out["quality"]["face_detected"] is True
        print(json.dumps(fusion_out, ensure_ascii=False, indent=2))
        print("\n✅ Phase 2 Smoke Test PASSED (Auto Face Crop + BMI_body + Quality Gate Fallback)")


if __name__ == "__main__":
    main()
