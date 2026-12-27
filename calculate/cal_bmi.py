"""
EvalFat AI — Phase 3: Two-Mode Core Prediction Engine (`Zero-Input` & `Precision`)
==================================================================================

รวมระบบทำนายองค์ประกอบร่างกาย 2 โหมดเข้ากับโมเดล NHANES Whole-Body DXA (`BayesianRidge`):

1. `predict_zero_input(front_image_path, side_image_path, age, sex, ...)`:
   - ไม่ต้องกรอกน้ำหนักและส่วนสูง
   - รัน Dual-Branch BMI (`BMI_body` + `BMI_face` -> `BMI_fused ± bmi_std`) + `WHtR` ไร้หน่วย
   - ส่ง `(Age, Sex, BMI_fused, WHtR)` เข้า NHANES `BayesianRidge (zero_input)`
   - คำนวณ Error Propagation รวมความคลาดเคลื่อนของ BMI เข้าไปใน `± std` ของ `% Body Fat`

2. `predict_precision(front_image_path, side_image_path, age, sex, height_cm, weight_kg, ...)`:
   - คำนวณ BMI จริงจากสูตร `weight_kg / ((height_cm / 100) ** 2)` (ห้ามเฉลี่ยกับ `BMI_face` เด็ดขาด)
   - รัน `BMI_face` เบื้องหลังเพื่อแจ้งเตือนเฉพาะกรณีค่าต่างกันเกิน `6.0 kg/m²` (กันพิมพ์ผิด)
   - ใช้ส่วนสูงจริงแปลงรอบเอวเป็น `Abdomen_cm` และ `WHtR` แล้วส่งเข้า NHANES `BayesianRidge (precision)`
   - คืนค่า `% Body Fat ± std`, `Fat Mass (kg)`, `Lean Body Mass (kg)`, `FMI`, `FFMI` และเกณฑ์ความเสี่ยงคลินิก

Usage (Smoke Test):
-------------------
.venv/bin/python calculate/cal_bmi.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calculate.cal_medic import (
    GallagherRefType,
    SexType,
    build_clinical_interpretation,
    classify_gallagher_bf,
    detect_borderline_gallagher,
)
from process.bmi_fusion import (
    BodyBMIEstimator,
    FaceToBMIViTEstimator,
    estimate_bmi_dual_branch,
)
from process.core import (
    _UnifiedPoseDetector,
    analyze_single_view,
    ellipse_circumference_ramanujan,
    load_image_with_exif,
    pixels_to_cm,
)
from process.stand import analyze_single_view_standing

PostureMode = Literal["standing", "hands_on_head"]

NHANES_UNIFIED_DIR = (
    PROJECT_ROOT / "benchmark_outputs" / "exported_models" / "vision4_cleaned" / "bayesianridge"
)
NHANES_ZERO_INPUT_DIR = NHANES_UNIFIED_DIR
NHANES_PRECISION_DIR = NHANES_UNIFIED_DIR

SCREENING_DISCLAIMER = (
    "ใช้เพื่อการคัดกรองเบื้องต้นเท่านั้น ไม่ใช่การวินิจฉัยทางการแพทย์ (Screening Only)"
)
FACE_BMI_SANITY_DIFF_THRESHOLD = 6.0


def _encode_sex(sex: SexType) -> float:
    s = sex.strip().lower()
    if s in ("male", "m", "1"):
        return 1.0
    if s in ("female", "f", "0", "2"):
        return 0.0
    raise ValueError(f"ค่า sex ไม่ถูกต้อง: '{sex}' (ต้องเป็น 'male' หรือ 'female')")


def _load_nhanes_model(model_dir: Path) -> Tuple[Pipeline, Dict[str, Any]]:
    cfg_path: Optional[Path] = None
    for name in ("model_config(new).json", "model_config.json"):
        cand = model_dir / name
        if cand.is_file():
            cfg_path = cand
            break
    if cfg_path is None:
        raise FileNotFoundError(
            f"ไม่พบโมเดล NHANES ที่ {model_dir} (กรุณารัน train/train_bodyfat.py ก่อน)"
        )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    pipe: Pipeline = joblib.load(model_dir / cfg["model_file"])
    return pipe, cfg


def _predict_bayesian_pipeline(pipe: Pipeline, X: np.ndarray) -> Tuple[float, float]:
    X_trans = pipe[:-1].transform(X)
    pred, std = pipe[-1].predict(X_trans, return_std=True)
    return float(np.asarray(pred).reshape(-1)[0]), float(np.asarray(std).reshape(-1)[0])


def _extract_two_view_analyses(
    front_image_path: Union[str, Path],
    side_image_path: Union[str, Path],
    user_height_cm: Optional[float],
    posture_mode: PostureMode,
) -> Tuple[np.ndarray, np.ndarray, Any, Any]:
    front_rgb = load_image_with_exif(front_image_path)
    side_rgb = load_image_with_exif(side_image_path)

    with _UnifiedPoseDetector(model_complexity=2, min_detection_confidence=0.65) as det:
        if posture_mode == "standing":
            front_res = analyze_single_view_standing(
                front_rgb, user_height_cm=user_height_cm, view_name="front", pose_detector=det
            )
            side_res = analyze_single_view_standing(
                side_rgb, user_height_cm=user_height_cm, view_name="side", pose_detector=det
            )
        else:
            front_res = analyze_single_view(
                front_rgb, user_height_cm=user_height_cm, view_name="front", pose_detector=det
            )
            side_res = analyze_single_view(
                side_rgb, user_height_cm=user_height_cm, view_name="side", pose_detector=det
            )
    return front_rgb, side_rgb, front_res, side_res


def _check_feature_bounds(feature_dict: Dict[str, float], cfg: Dict[str, Any]) -> List[str]:
    warnings: List[str] = []
    stats = cfg.get("feature_stats") or {}
    for col in cfg.get("features", []):
        if col in stats and col in feature_dict:
            val = float(feature_dict[col])
            lo, hi = float(stats[col]["min"]), float(stats[col]["max"])
            if val < lo or val > hi:
                warnings.append(f"ค่า {col}={val:.4g} อยู่นอกช่วงข้อมูลเทรน NHANES ({lo:.4g}–{hi:.4g})")
    return warnings


# ---------------------------------------------------------------------------
# Mode 1: Zero-Input Prediction (Photos + Age + Sex Only)
# ---------------------------------------------------------------------------
def predict_zero_input(
    front_image_path: Union[str, Path],
    side_image_path: Union[str, Path],
    age: float,
    sex: SexType = "male",
    *,
    posture_mode: PostureMode = "standing",
    gallagher_reference: GallagherRefType = "asian",
    nhanes_model_dir: Path = NHANES_ZERO_INPUT_DIR,
) -> Dict[str, Any]:
    """Predict % Body Fat ± std WITHOUT requiring user weight or height."""
    sex_num = _encode_sex(sex)
    is_female = sex_num == 0.0

    front_rgb, _, front_res, side_res = _extract_two_view_analyses(
        front_image_path, side_image_path, user_height_cm=None, posture_mode=posture_mode
    )

    # 1. Dual-Branch BMI (BMI_body + BMI_face -> BMI_fused ± bmi_std)
    bmi_res = estimate_bmi_dual_branch(
        front_image_rgb=front_rgb,
        all_landmarks_px=front_res.all_landmarks_px,
        height_px=front_res.height_px,
        is_female=is_female,
        w_front_px=front_res.waist.width_px,
        w_side_px=side_res.waist.width_px,
        mask_area_px=float(front_res.binary_mask.sum()),
        body_estimator=BodyBMIEstimator(),
        face_estimator=FaceToBMIViTEstimator(),
    )
    if bmi_res["status"] != "success" or bmi_res["bmi_fused"] is None:
        return {
            "status": "error",
            "mode": "zero_input",
            "error": "ไม่สามารถประมาณค่า BMI จากทั้งสายลำตัวและสายใบหน้าได้",
            "bmi_estimation": bmi_res,
            "disclaimer": SCREENING_DISCLAIMER,
        }

    bmi_fused = float(bmi_res["bmi_fused"])
    bmi_std = float(bmi_res["bmi_std"])

    # 2. Scale-invariant WHtR (pixel units cancel completely)
    whtr = float(
        ellipse_circumference_ramanujan(
            front_res.waist.width_ratio,
            side_res.waist.width_ratio,
        )
    )

    # 3. NHANES BayesianRidge (zero_input: ['Age', 'Sex', 'BMI', 'WHtR'])
    pipe, cfg = _load_nhanes_model(nhanes_model_dir)
    feat_dict = {"Age": float(age), "Sex": sex_num, "BMI": bmi_fused, "WHtR": whtr}
    cols: List[str] = list(cfg["features"])
    X = np.array([[feat_dict[c] for c in cols]], dtype=np.float64)

    bf_pred, bf_model_std = _predict_bayesian_pipeline(pipe, X)

    # 4. Exact first-order Gaussian Error Propagation from BMI uncertainty into % Body Fat ± std
    bmi_idx = cols.index("BMI")
    scaler_std_bmi = float(pipe.named_steps["scaler"].scale_[bmi_idx])
    coef_bmi = float(pipe.named_steps["model"].coef_[bmi_idx])
    d_bf_d_bmi = coef_bmi / max(scaler_std_bmi, 1e-8)
    bf_propagated_std = math.sqrt(bf_model_std ** 2 + (d_bf_d_bmi * bmi_std) ** 2)

    # 5. Clinical Risk Classification (Gallagher + Borderline + WHtR)
    bf_cat, age_band, _, age_warn = classify_gallagher_bf(
        bf_pred, age=age, sex=sex, reference=gallagher_reference
    )
    borderline = detect_borderline_gallagher(
        bf_pred, bf_propagated_std, age=age, sex=sex, reference=gallagher_reference
    )
    whtr_risk = "Normal" if whtr < 0.50 else ("Increased Risk" if whtr < 0.60 else "High Risk")

    warnings: List[str] = list(bmi_res.get("warnings") or [])
    warnings.extend(_check_feature_bounds(feat_dict, cfg))
    if age_warn:
        warnings.append(age_warn)

    return {
        "status": "success",
        "mode": "zero_input",
        "posture_mode": posture_mode,
        "inputs": {"age": float(age), "sex": sex},
        "bmi_estimation": bmi_res,
        "features_used": {k: round(v, 4) for k, v in feat_dict.items()},
        "prediction": {
            "body_fat_pct": round(bf_pred, 2),
            "body_fat_std_total": round(bf_propagated_std, 2),
            "body_fat_std_model_only": round(bf_model_std, 2),
            "body_fat_std_from_bmi": round(abs(d_bf_d_bmi * bmi_std), 2),
            "body_fat_range_68_pct": [borderline["lower_bf_pct"], borderline["upper_bf_pct"]],
        },
        "clinical_risk": {
            "gallagher_category": bf_cat,
            "gallagher_reference": gallagher_reference,
            "gallagher_age_band": age_band,
            "whtr": round(whtr, 4),
            "whtr_risk": whtr_risk,
            "borderline": borderline,
        },
        "model_info": {
            "model_name": cfg["model_name"],
            "n_samples": cfg["n_samples"],
            "cv_rmse": cfg["cv_rmse"],
            "sklearn_version": cfg["sklearn_version"],
        },
        "warnings": warnings,
        "disclaimer": SCREENING_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# Mode 2: Precision Prediction (Photos + Age + Sex + Height + Weight)
# ---------------------------------------------------------------------------
def predict_precision(
    front_image_path: Union[str, Path],
    side_image_path: Union[str, Path],
    age: float,
    sex: SexType,
    height_cm: float,
    weight_kg: float,
    *,
    posture_mode: PostureMode = "standing",
    gallagher_reference: GallagherRefType = "asian",
    nhanes_model_dir: Path = NHANES_PRECISION_DIR,
) -> Dict[str, Any]:
    """Predict % Body Fat ± std, Fat Mass (kg), and Lean Body Mass (kg) using true height & weight.

    STRICT RULE: Never averages true BMI with BMI_face. `BMI_face` runs quietly in the
    background ONLY to warn if `|BMI_true - BMI_face| > 6.0 kg/m²` (possible input typo).
    """
    if height_cm <= 0 or weight_kg <= 0:
        raise ValueError("height_cm และ weight_kg ต้องมากกว่า 0")

    sex_num = _encode_sex(sex)
    bmi_true = float(weight_kg) / ((float(height_cm) / 100.0) ** 2)

    front_rgb, _, front_res, side_res = _extract_two_view_analyses(
        front_image_path, side_image_path, user_height_cm=float(height_cm), posture_mode=posture_mode
    )

    # แปลงความกว้างเอวหน้า-ข้างเป็น ซม. จริงด้วย height_cm -> Abdomen_cm และ WHtR
    w_front_cm = pixels_to_cm(front_res.waist.width_px, front_res.height_px, float(height_cm))
    w_side_cm = pixels_to_cm(side_res.waist.width_px, side_res.height_px, float(height_cm))
    abdomen_cm = float(ellipse_circumference_ramanujan(w_front_cm, w_side_cm))
    whtr = abdomen_cm / float(height_cm)

    # Background sanity check with BMI_face (NEVER fused with true BMI!)
    warnings: List[str] = []
    face_sanity: Dict[str, Any] = {"checked": False, "bmi_face": None, "diff_kg_m2": None, "typo_warning": False}
    face_est = FaceToBMIViTEstimator()
    if face_est.available:
        f_out = face_est.predict(front_rgb, front_res.all_landmarks_px)
        if f_out["available"] and f_out["bmi_face"] is not None:
            diff = abs(bmi_true - float(f_out["bmi_face"]))
            face_sanity = {
                "checked": True,
                "bmi_face": round(float(f_out["bmi_face"]), 2),
                "diff_kg_m2": round(diff, 2),
                "typo_warning": diff > FACE_BMI_SANITY_DIFF_THRESHOLD,
            }
            if diff > FACE_BMI_SANITY_DIFF_THRESHOLD:
                warnings.append(
                    f"ค่า BMI จากน้ำหนัก/ส่วนสูง ({bmi_true:.2f}) ต่างจาก BMI ใบหน้า ({f_out['bmi_face']:.2f}) "
                    f"เกิน {FACE_BMI_SANITY_DIFF_THRESHOLD:.1f} kg/m² — กรุณาตรวจสอบว่าพิมพ์น้ำหนักหรือส่วนสูงผิดหรือไม่"
                )

    # NHANES BayesianRidge (precision: ['Age', 'Sex', 'BMI', 'Abdomen_cm', 'WHtR'])
    pipe, cfg = _load_nhanes_model(nhanes_model_dir)
    feat_dict = {
        "Age": float(age),
        "Sex": sex_num,
        "BMI": bmi_true,
        "Abdomen_cm": abdomen_cm,
        "WHtR": whtr,
    }
    cols: List[str] = list(cfg["features"])
    X = np.array([[feat_dict[c] for c in cols]], dtype=np.float64)

    bf_pred, bf_std = _predict_bayesian_pipeline(pipe, X)
    warnings.extend(_check_feature_bounds(feat_dict, cfg))

    # Clinical interpretation (Fat Mass kg, Lean Body Mass / FFM kg, FMI, FFMI, Gallagher, Kelly, Central Obesity)
    clinical = build_clinical_interpretation(
        bf_pct=bf_pred,
        bf_std=bf_std,
        weight_kg=float(weight_kg),
        height_cm=float(height_cm),
        age=float(age),
        abdomen_cm=abdomen_cm,
        whtr=whtr,
        sex=sex,
        gallagher_reference=gallagher_reference,
        extra_warnings=warnings,
    )

    return {
        "status": "success",
        "mode": "precision",
        "posture_mode": posture_mode,
        "features_used": {k: round(v, 4) for k, v in feat_dict.items()},
        "face_bmi_sanity_check": face_sanity,
        "prediction": {
            "body_fat_pct": clinical["body_composition"]["body_fat_pct"],
            "body_fat_std_pct": clinical["body_composition"]["body_fat_std_pct"],
            "fat_mass_kg": clinical["body_composition"]["fat_mass_kg"],
            "fat_mass_std_kg": clinical["body_composition"]["fat_mass_std_kg"],
            "lean_body_mass_kg": clinical["body_composition"]["ffm_kg"],
            "bmi_true_kg_m2": clinical["body_composition"]["bmi_kg_m2"],
            "fmi_kg_m2": clinical["body_composition"]["fmi_kg_m2"],
            "ffmi_kg_m2": clinical["body_composition"]["ffmi_kg_m2"],
        },
        "clinical_report": clinical,
        "model_info": {
            "model_name": cfg["model_name"],
            "n_samples": cfg["n_samples"],
            "cv_rmse": cfg["cv_rmse"],
            "sklearn_version": cfg["sklearn_version"],
        },
        "warnings": clinical["warnings"],
        "disclaimer": SCREENING_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# Phase 3 Smoke Test (Both Modes on Real Photos)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample_front = PROJECT_ROOT / "Front-Side" / "D003-1.jpg"
    sample_side = PROJECT_ROOT / "Front-Side" / "D003-2.jpg"

    print("=" * 78)
    print("Phase 3 Smoke Test — Mode 1: predict_zero_input (No Weight / No Height)")
    print("=" * 78)
    out_zero = predict_zero_input(
        front_image_path=sample_front,
        side_image_path=sample_side,
        age=59,
        sex="male",
        posture_mode="standing",
    )
    assert out_zero["status"] == "success"
    assert not math.isnan(out_zero["prediction"]["body_fat_pct"])
    assert out_zero["prediction"]["body_fat_std_total"] > out_zero["prediction"]["body_fat_std_model_only"]
    assert "Screening Only" in out_zero["disclaimer"]
    print(json.dumps(out_zero, ensure_ascii=False, indent=2))

    print("\n" + "=" * 78)
    print("Phase 3 Smoke Test — Mode 2: predict_precision (True Height=165 cm, Weight=67 kg)")
    print("=" * 78)
    out_prec = predict_precision(
        front_image_path=sample_front,
        side_image_path=sample_side,
        age=59,
        sex="male",
        height_cm=165.0,
        weight_kg=67.0,
        posture_mode="standing",
    )
    assert out_prec["status"] == "success"
    assert not math.isnan(out_prec["prediction"]["body_fat_pct"])
    assert abs(out_prec["prediction"]["bmi_true_kg_m2"] - 24.61) < 0.02
    assert abs(
        (out_prec["prediction"]["fmi_kg_m2"] + out_prec["prediction"]["ffmi_kg_m2"])
        - out_prec["prediction"]["bmi_true_kg_m2"]
    ) < 0.05
    assert "Screening Only" in out_prec["disclaimer"]
    print(json.dumps(out_prec, ensure_ascii=False, indent=2))

    print("\n🎉 PHASE 3 SMOKE TEST PASSED FOR BOTH ZERO-INPUT AND PRECISION MODES!")
