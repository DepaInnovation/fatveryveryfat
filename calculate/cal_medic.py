"""
EvalFat AI — Clinical Calculation, Interpretation & Model Inference (`calculate/calculate.py`)
============================================================================================

รวม 2 ส่วนหลักไว้ในไฟล์เดียว:
1. Clinical Interpreter: แปลง `% Body Fat (± std)` เป็นหน่วยทางการแพทย์จริง
   (`BMI`, `Fat Mass ± std`, `FFM`, `FMI`, `FFMI`), เทียบตาราง Gallagher (2000),
   Kelly FMI (2009), Central Obesity (Abdomen / WHtR) และ Borderline Detection
2. Production Inference: โหลดโมเดล `.joblib` / `.cbm` + `model_config.json`
   (รองรับ `return_std=True` จาก Pipeline อย่างปลอดภัย), ตรวจสอบ out-of-range warnings
   และเชื่อมต่อ End-to-End กับผลลัพธ์จาก `process/`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import joblib
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except ImportError:
    CatBoostRegressor = None  # type: ignore[assignment,misc]
    HAS_CATBOOST = False

SexType = Literal["male", "female"]
GallagherRefType = Literal["standard", "asian"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VISION4_BAYESIAN_DIR = (
    PROJECT_ROOT / "benchmark_outputs" / "exported_models" / "vision4_cleaned" / "bayesianridge"
)
DEFAULT_VISION4_FALLBACK_DIR = (
    PROJECT_ROOT / "benchmark_outputs" / "exported_models" / "vision4_cleaned" / "ols_linear"
)

MEDICAL_DISCLAIMER_TH = (
    "ผลลัพธ์นี้เป็นการคัดกรองและประเมินองค์ประกอบร่างกายเบื้องต้นด้วยปัญญาประดิษฐ์ "
    "ไม่ใช่การวินิจฉัยทางการแพทย์ กรุณาปรึกษาแพทย์หรือตรวจยืนยันด้วยวิธีมาตรฐาน (เช่น DXA/BIA) "
    "หากต้องการวางแผนการรักษาหรือดูแลสุขภาพเชิงลึก"
)
MEDICAL_DISCLAIMER_EN = (
    "This report is an AI-based preliminary health screening and not a clinical medical diagnosis. "
    "Please consult a healthcare professional or confirm with reference methods (e.g., DXA/BIA) "
    "for clinical decision-making."
)

# ---------------------------------------------------------------------------
# 1. Clinical Reference Tables
# ---------------------------------------------------------------------------
GALLAGHER_THRESHOLDS: Dict[str, Dict[str, Dict[str, Tuple[float, float, float]]]] = {
    "male": {
        "standard": {
            "20-39": (8.0, 20.0, 25.0),
            "40-59": (11.0, 22.0, 28.0),
            "60-79": (13.0, 25.0, 30.0),
        },
        "asian": {
            "20-39": (13.0, 23.0, 28.0),
            "40-59": (13.0, 24.0, 29.0),
            "60-79": (14.0, 24.0, 29.0),
        },
    },
    "female": {
        "standard": {
            "20-39": (21.0, 33.0, 39.0),
            "40-59": (23.0, 34.0, 40.0),
            "60-79": (24.0, 36.0, 42.0),
        },
        "asian": {
            "20-39": (25.0, 35.0, 40.0),
            "40-59": (25.0, 36.0, 41.0),
            "60-79": (25.0, 36.0, 41.0),
        },
    },
}

GALLAGHER_LABELS_TH: Dict[str, str] = {
    "Low": "ไขมันต่ำกว่าเกณฑ์ (Low)",
    "Healthy": "สมส่วน / ปกติ (Healthy)",
    "Overfat": "ไขมันเกิน (Overfat)",
    "Obese": "ภาวะอ้วน / ไขมันสะสมสูง (Obese)",
}

KELLY_FMI_THRESHOLDS: Dict[str, Tuple[float, float, float, float, float]] = {
    "male": (3.0, 6.0, 9.0, 12.0, 15.0),
    "female": (5.0, 9.0, 13.0, 17.0, 21.0),
}

KELLY_FMI_LABELS_TH: Dict[str, str] = {
    "Fat Deficit": "ไขมันต่ำกว่าเกณฑ์ (Fat Deficit)",
    "Normal": "ปกติ / สมส่วน (Normal)",
    "Excess Fat": "ไขมันเกิน (Excess Fat)",
    "Obese Class I": "อ้วนระดับ 1 (Obese Class I)",
    "Obese Class II": "อ้วนระดับ 2 (Obese Class II)",
    "Obese Class III": "อ้วนระดับ 3 (Obese Class III)",
}

ABDOMEN_ASIAN_HIGH_RISK_CM: Dict[str, float] = {
    "male": 90.0,
    "female": 80.0,
}


# ---------------------------------------------------------------------------
# 2. Clinical Classification Functions
# ---------------------------------------------------------------------------
def _resolve_gallagher_age_band(age: float) -> Tuple[str, Optional[str]]:
    if age < 20:
        return "20-39", f"อายุ {age:.0f} ปี ต่ำกว่าช่วงมาตรฐาน Gallagher (20–79 ปี) — อ้างอิงกลุ่ม 20–39 ปีแทน"
    if age < 40:
        return "20-39", None
    if age < 60:
        return "40-59", None
    if age <= 79:
        return "60-79", None
    return "60-79", f"อายุ {age:.0f} ปี สูงกว่าช่วงมาตรฐาน Gallagher (20–79 ปี) — อ้างอิงกลุ่ม 60–79 ปีแทน"


def classify_gallagher_bf(
    bf_pct: float,
    age: float,
    sex: SexType = "male",
    reference: GallagherRefType = "standard",
) -> Tuple[str, str, Tuple[float, float, float], Optional[str]]:
    """Classify % Body Fat according to Gallagher et al. (2000) AJCN cutoffs."""
    sex_key = sex.lower()
    if sex_key not in GALLAGHER_THRESHOLDS:
        raise ValueError(f"Unsupported sex: '{sex}' (must be 'male' or 'female')")
    if reference not in GALLAGHER_THRESHOLDS[sex_key]:
        raise ValueError(f"Unsupported reference: '{reference}' (must be 'standard' or 'asian')")

    age_band, age_warning = _resolve_gallagher_age_band(age)
    low_cut, healthy_cut, overfat_cut = GALLAGHER_THRESHOLDS[sex_key][reference][age_band]

    if bf_pct < low_cut:
        cat = "Low"
    elif bf_pct < healthy_cut:
        cat = "Healthy"
    elif bf_pct < overfat_cut:
        cat = "Overfat"
    else:
        cat = "Obese"

    return cat, age_band, (low_cut, healthy_cut, overfat_cut), age_warning


def classify_kelly_fmi(fmi: float, sex: SexType = "male") -> str:
    """Classify Fat Mass Index (kg/m²) according to Kelly et al. (2009) NHANES DXA."""
    sex_key = sex.lower()
    if sex_key not in KELLY_FMI_THRESHOLDS:
        raise ValueError(f"Unsupported sex: '{sex}' (must be 'male' or 'female')")

    t_def, t_norm, t_exc, t_ob1, t_ob2 = KELLY_FMI_THRESHOLDS[sex_key]
    if fmi < t_def:
        return "Fat Deficit"
    if fmi <= t_norm:
        return "Normal"
    if fmi <= t_exc:
        return "Excess Fat"
    if fmi <= t_ob1:
        return "Obese Class I"
    if fmi <= t_ob2:
        return "Obese Class II"
    return "Obese Class III"


def classify_central_obesity(
    abdomen_cm: float,
    whtr: float,
    sex: SexType = "male",
) -> Dict[str, Any]:
    """Evaluate Central Obesity risk from Asian Abdomen cutoff and WHtR."""
    sex_key = sex.lower()
    abd_cutoff = ABDOMEN_ASIAN_HIGH_RISK_CM.get(sex_key, 90.0)
    abd_high_risk = abdomen_cm >= abd_cutoff

    if whtr < 0.50:
        whtr_cat = "Normal"
        whtr_label_th = "ปกติ (< 0.50)"
    elif whtr < 0.60:
        whtr_cat = "Increased Risk"
        whtr_label_th = "ความเสี่ยงเพิ่มขึ้น (0.50–0.59)"
    else:
        whtr_cat = "High Risk"
        whtr_label_th = "ความเสี่ยงสูง (≥ 0.60)"

    overall_high = bool(abd_high_risk or whtr >= 0.60)
    overall_elevated = bool(not overall_high and whtr >= 0.50)

    if overall_high:
        overall_en = "High Central Obesity Risk"
        overall_th = "มีความเสี่ยงภาวะอ้วนลงพุงสูง"
    elif overall_elevated:
        overall_en = "Increased Central Obesity Risk"
        overall_th = "มีความเสี่ยงภาวะอ้วนลงพุงเพิ่มขึ้น"
    else:
        overall_en = "Normal"
        overall_th = "รอบเอวอยู่ในเกณฑ์ปกติ"

    return {
        "abdomen_cm": round(abdomen_cm, 2),
        "abdomen_cutoff_asian_cm": abd_cutoff,
        "abdomen_risk": "High Risk" if abd_high_risk else "Normal",
        "abdomen_risk_th": (
            f"ความเสี่ยงสูง (≥ {abd_cutoff:.0f} ซม.)"
            if abd_high_risk
            else f"ปกติ (< {abd_cutoff:.0f} ซม.)"
        ),
        "whtr": round(whtr, 4),
        "whtr_risk": whtr_cat,
        "whtr_risk_th": whtr_label_th,
        "overall_risk": overall_en,
        "overall_risk_th": overall_th,
    }


def detect_borderline_gallagher(
    bf_pct: float,
    bf_std: float,
    age: float,
    sex: SexType = "male",
    reference: GallagherRefType = "standard",
) -> Dict[str, Any]:
    """Detect whether [bf_pct - bf_std, bf_pct + bf_std] crosses Gallagher category cutoffs."""
    lower_bf = float(max(2.0, min(70.0, bf_pct - bf_std)))
    upper_bf = float(max(2.0, min(70.0, bf_pct + bf_std)))

    cat_low, _, _, _ = classify_gallagher_bf(lower_bf, age, sex, reference)
    cat_mid, _, _, _ = classify_gallagher_bf(bf_pct, age, sex, reference)
    cat_high, _, _, _ = classify_gallagher_bf(upper_bf, age, sex, reference)

    ordered_all = ["Low", "Healthy", "Overfat", "Obese"]
    overlapping = ordered_all[ordered_all.index(cat_low) : ordered_all.index(cat_high) + 1]
    is_borderline = len(overlapping) > 1

    if is_borderline:
        cats_en = " / ".join(overlapping)
        cats_th = " / ".join(GALLAGHER_LABELS_TH[c] for c in overlapping)
        note_th = (
            f"ค่าประเมินอยู่ในช่วงคาบเกี่ยว ({lower_bf:.2f}%–{upper_bf:.2f}%) "
            f"ซึ่งคร่อมเกณฑ์ {cats_th} แนะนำให้ตรวจยืนยันเพิ่มเติมด้วยวิธีมาตรฐาน เช่น DXA หรือ BIA"
        )
        note_en = (
            f"Estimated range ({lower_bf:.2f}%–{upper_bf:.2f}%) overlaps multiple categories "
            f"({cats_en}). Confirmatory assessment using a reference method (e.g., DXA/BIA) is recommended."
        )
    else:
        note_th = (
            f"ค่าประเมินและช่วงความไม่แน่นอน ({lower_bf:.2f}%–{upper_bf:.2f}%) "
            f"อยู่ในระดับ {GALLAGHER_LABELS_TH[cat_mid]} อย่างชัดเจน"
        )
        note_en = (
            f"Estimated range ({lower_bf:.2f}%–{upper_bf:.2f}%) falls consistently "
            f"within the '{cat_mid}' category."
        )

    return {
        "is_borderline": is_borderline,
        "lower_bf_pct": round(lower_bf, 2),
        "upper_bf_pct": round(upper_bf, 2),
        "overlapping_categories": overlapping,
        "explanation_th": note_th,
        "explanation_en": note_en,
    }


def build_clinical_interpretation(
    bf_pct: float,
    bf_std: float,
    weight_kg: float,
    height_cm: float,
    age: float,
    abdomen_cm: float,
    whtr: Optional[float] = None,
    *,
    sex: SexType = "male",
    gallagher_reference: GallagherRefType = "asian",
    extra_warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Convert predicted % Body Fat (± std) into full clinical metrics & risk tables."""
    if weight_kg <= 0 or height_cm <= 0:
        raise ValueError("weight_kg and height_cm must be positive numbers.")

    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    whtr_val = float(whtr) if whtr is not None else (abdomen_cm / height_cm)

    fat_mass_kg = weight_kg * (bf_pct / 100.0)
    fat_mass_std_kg = weight_kg * (bf_std / 100.0)
    ffm_kg = weight_kg - fat_mass_kg
    fmi = fat_mass_kg / (height_m ** 2)
    ffmi = ffm_kg / (height_m ** 2)

    bf_cat, age_band, cutoffs, age_warn = classify_gallagher_bf(
        bf_pct=bf_pct, age=age, sex=sex, reference=gallagher_reference
    )
    borderline = detect_borderline_gallagher(
        bf_pct=bf_pct, bf_std=bf_std, age=age, sex=sex, reference=gallagher_reference
    )
    fmi_cat = classify_kelly_fmi(fmi=fmi, sex=sex)
    central = classify_central_obesity(abdomen_cm=abdomen_cm, whtr=whtr_val, sex=sex)

    warnings: List[str] = list(extra_warnings or [])
    if age_warn:
        warnings.append(age_warn)

    return {
        "inputs": {
            "sex": sex,
            "age": round(float(age), 1),
            "height_cm": round(float(height_cm), 2),
            "weight_kg": round(float(weight_kg), 2),
            "abdomen_cm": round(float(abdomen_cm), 2),
            "whtr": round(whtr_val, 4),
        },
        "body_composition": {
            "body_fat_pct": round(bf_pct, 2),
            "body_fat_std_pct": round(bf_std, 2),
            "body_fat_range_68_pct": [borderline["lower_bf_pct"], borderline["upper_bf_pct"]],
            "bmi_kg_m2": round(bmi, 2),
            "fat_mass_kg": round(fat_mass_kg, 2),
            "fat_mass_std_kg": round(fat_mass_std_kg, 2),
            "ffm_kg": round(ffm_kg, 2),
            "fmi_kg_m2": round(fmi, 2),
            "ffmi_kg_m2": round(ffmi, 2),
        },
        "classifications": {
            "gallagher_body_fat": {
                "reference": gallagher_reference,
                "sex": sex,
                "age_band": age_band,
                "cutoffs_pct": {
                    "low_lt": cutoffs[0],
                    "healthy_lt": cutoffs[1],
                    "overfat_lt": cutoffs[2],
                },
                "category": bf_cat,
                "category_th": GALLAGHER_LABELS_TH[bf_cat],
            },
            "kelly_fmi": {
                "reference": "Kelly et al. (2009) NHANES DXA",
                "sex": sex,
                "fmi_kg_m2": round(fmi, 2),
                "category": fmi_cat,
                "category_th": KELLY_FMI_LABELS_TH[fmi_cat],
            },
            "central_obesity": central,
        },
        "uncertainty_borderline": borderline,
        "warnings": warnings,
        "medical_disclaimer": {
            "th": MEDICAL_DISCLAIMER_TH,
            "en": MEDICAL_DISCLAIMER_EN,
        },
    }


# ---------------------------------------------------------------------------
# 3. Model Loading & End-to-End Clinical Inference
# ---------------------------------------------------------------------------
class EvalFatClinicalPredictor:
    """Reusable predictor wrapping an exported model + `model_config.json` + clinical interpreter."""

    @staticmethod
    def _find_config_path(model_dir: Path) -> Optional[Path]:
        for name in ("model_config(new).json", "model_config.json"):
            candidate = model_dir / name
            if candidate.is_file():
                return candidate
        return None

    def __init__(self, model_dir: Optional[Union[str, Path]] = None) -> None:
        if model_dir is not None:
            resolved_dir = Path(model_dir)
        elif self._find_config_path(DEFAULT_VISION4_BAYESIAN_DIR) is not None:
            resolved_dir = DEFAULT_VISION4_BAYESIAN_DIR
        elif self._find_config_path(DEFAULT_VISION4_FALLBACK_DIR) is not None:
            resolved_dir = DEFAULT_VISION4_FALLBACK_DIR
        else:
            raise FileNotFoundError(
                f"ไม่พบโฟลเดอร์โมเดลที่ Export ไว้ใน {DEFAULT_VISION4_BAYESIAN_DIR} "
                "(กรุณารัน train/train_bodyfat.py หรือ train/train.py เพื่อ Export โมเดลก่อน)"
            )

        self.model_dir: Path = resolved_dir
        found_cfg = self._find_config_path(resolved_dir)
        if found_cfg is None:
            raise FileNotFoundError(f"ไม่พบไฟล์ model_config(new).json หรือ model_config.json ใน {resolved_dir}")
        self.config_path: Path = found_cfg

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = json.load(f)

        self.feature_columns: List[str] = list(self.config["feature_columns"])
        self.model_format: str = str(self.config.get("model_format", "joblib"))
        self.model_path: Path = resolved_dir / self.config["model_file"]
        self.fallback_std: float = float(self.config.get("fallback_uncertainty_std", 4.17))
        self.model: Any = self._load_model()

    def _load_model(self) -> Any:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์โมเดล: {self.model_path}")
        if self.model_format == "catboost_cbm":
            if not HAS_CATBOOST or CatBoostRegressor is None:
                raise ImportError("ต้องติดตั้ง catboost ก่อนโหลดไฟล์ .cbm")
            cb = CatBoostRegressor()
            cb.load_model(str(self.model_path))
            return cb
        return joblib.load(self.model_path)

    def _predict_raw(self, X: np.ndarray) -> Tuple[float, float, str]:
        """Safely predict `(bf_pct, bf_std, std_source)` supporting Pipeline `return_std=True`."""
        if self.model_format == "catboost_cbm":
            pred = float(np.asarray(self.model.predict(X)).reshape(-1)[0])
            return pred, self.fallback_std, "cv_rmse_fallback"

        if isinstance(self.model, Pipeline):
            final_est = self.model[-1]
            if isinstance(final_est, (BayesianRidge, GaussianProcessRegressor)):
                X_trans = self.model[:-1].transform(X)
                pred_arr, std_arr = final_est.predict(X_trans, return_std=True)
                return (
                    float(np.asarray(pred_arr).reshape(-1)[0]),
                    float(np.asarray(std_arr).reshape(-1)[0]),
                    "native_return_std",
                )
            pred = float(np.asarray(self.model.predict(X)).reshape(-1)[0])
            return pred, self.fallback_std, "cv_rmse_fallback"

        if isinstance(self.model, (BayesianRidge, GaussianProcessRegressor)):
            pred_arr, std_arr = self.model.predict(X, return_std=True)
            return (
                float(np.asarray(pred_arr).reshape(-1)[0]),
                float(np.asarray(std_arr).reshape(-1)[0]),
                "native_return_std",
            )

        pred = float(np.asarray(self.model.predict(X)).reshape(-1)[0])
        return pred, self.fallback_std, "cv_rmse_fallback"

    def _check_input_warnings(
        self,
        feature_dict: Dict[str, float],
        sex: SexType,
    ) -> List[str]:
        warnings: List[str] = []

        scope_note = str(self.config.get("dataset_scope_note", "")).lower()
        if sex.lower() == "female" and "male" in scope_note and "female" not in scope_note:
            warnings.append(
                "คำเตือนด้านกลุ่มตัวอย่าง: โมเดลชุดนี้เทรนจากข้อมูลเพศชายผู้ใหญ่ (adult male, age 22–81) "
                "ผลทำนายสำหรับเพศหญิงอาจมีความคลาดเคลื่อน ควรใช้เพื่ออ้างอิงเบื้องต้นเท่านั้น"
            )

        feature_stats = self.config.get("feature_stats") or {}
        for col in self.feature_columns:
            if col not in feature_stats:
                continue
            val = float(feature_dict[col])
            lo = float(feature_stats[col]["min"])
            hi = float(feature_stats[col]["max"])
            if val < lo or val > hi:
                warnings.append(
                    f"ค่า {col}={val:.4g} อยู่นอกช่วงข้อมูลเทรน ({lo:.4g}–{hi:.4g}) — ความแม่นยำอาจลดลง"
                )
        return warnings

    def predict_clinical_report(
        self,
        *,
        age: float,
        weight_kg: float,
        height_cm: float,
        abdomen_cm: float,
        sex: SexType = "male",
        gallagher_reference: GallagherRefType = "asian",
        extra_features: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Predict % Body Fat (± std) and return the complete clinical report JSON dict."""
        if weight_kg <= 0 or height_cm <= 0:
            raise ValueError("weight_kg และ height_cm ต้องมากกว่า 0")

        bmi = weight_kg / ((height_cm / 100.0) ** 2)
        whtr = abdomen_cm / height_cm

        sex_encoding = self.config.get("sex_encoding") or {"male": 1.0, "female": 0.0}
        sex_num = float(sex_encoding.get(sex.lower(), 1.0 if sex.lower() == "male" else 0.0))

        feature_dict: Dict[str, float] = dict(extra_features or {})
        feature_dict.update(
            {
                "Age": float(age),
                "Sex": sex_num,
                "BMI": float(bmi),
                "Abdomen": float(abdomen_cm),
                "Abdomen_cm": float(abdomen_cm),
                "WHtR": float(whtr),
            }
        )

        missing = [c for c in self.feature_columns if c not in feature_dict or feature_dict[c] is None]
        if missing:
            raise ValueError(
                f"โมเดล '{self.config['model_name']}' ({self.config.get('experiment_key', self.config.get('mode', 'unknown'))}) "
                f"ขาดฟีเจอร์ที่จำเป็น: {missing}"
            )

        X = np.array([[float(feature_dict[c]) for c in self.feature_columns]], dtype=np.float64)
        bf_pct, bf_std, std_source = self._predict_raw(X)
        warnings = self._check_input_warnings(feature_dict, sex=sex)

        clinical = build_clinical_interpretation(
            bf_pct=bf_pct,
            bf_std=bf_std,
            weight_kg=weight_kg,
            height_cm=height_cm,
            age=age,
            abdomen_cm=abdomen_cm,
            whtr=whtr,
            sex=sex,
            gallagher_reference=gallagher_reference,
            extra_warnings=warnings,
        )

        return {
            "status": "success",
            "model_info": {
                "model_name": self.config["model_name"],
                "experiment_key": self.config.get("experiment_key") or self.config.get("mode", "unknown"),
                "feature_columns": self.feature_columns,
                "uncertainty_source": std_source,
                "cv_rmse": self.config.get("cv_metrics", {}).get("rmse_mean") or self.config.get("cv_rmse"),
                "dataset_scope_note": self.config.get("dataset_scope_note"),
            },
            "clinical_report": clinical,
        }


def predict_from_vision_output(
    vision_result: Dict[str, Any],
    *,
    weight_kg: float,
    age: Optional[float] = None,
    height_cm: Optional[float] = None,
    sex: SexType = "male",
    gallagher_reference: GallagherRefType = "asian",
    model_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """End-to-end bridge connecting `process/` vision output to clinical report JSON."""
    if vision_result.get("status") != "success":
        return {
            "status": "error",
            "error": vision_result.get("error") or {"code": "VISION_ERROR", "message": "Vision pipeline failed"},
            "clinical_report": None,
        }

    ml_table = vision_result.get("ml_table") or {}
    features = vision_result.get("features") or {}

    resolved_age = age if age is not None else ml_table.get("Age")
    resolved_height = height_cm if height_cm is not None else features.get("user_height_cm")
    resolved_abdomen = ml_table.get("Abdomen")

    if resolved_age is None or resolved_height is None or resolved_abdomen is None:
        return {
            "status": "error",
            "error": {
                "code": "MISSING_VISION_FEATURES",
                "message": (
                    f"ข้อมูลจาก Vision ไม่ครบสำหรับทำนาย (age={resolved_age}, "
                    f"height_cm={resolved_height}, abdomen_cm={resolved_abdomen})"
                ),
            },
            "clinical_report": None,
        }

    predictor = EvalFatClinicalPredictor(model_dir=model_dir)
    extra_feats = {
        k: float(v)
        for k, v in ml_table.items()
        if v is not None and not str(k).startswith("_")
    }
    response = predictor.predict_clinical_report(
        age=float(resolved_age),
        weight_kg=float(weight_kg),
        height_cm=float(resolved_height),
        abdomen_cm=float(resolved_abdomen),
        sex=sex,
        gallagher_reference=gallagher_reference,
        extra_features=extra_feats,
    )
    vision_warnings = vision_result.get("warnings") or []
    if vision_warnings:
        response["clinical_report"]["warnings"] = (
            list(vision_warnings) + response["clinical_report"]["warnings"]
        )
    response["vision_mode"] = vision_result.get("mode")
    return response


def format_clinical_report_txt(response: Dict[str, Any]) -> str:
    """Format a `predict_clinical_report` response into an easy-to-read Thai text report."""
    if response.get("status") != "success":
        err = response.get("error") or {}
        return f"[ERROR] {err.get('code', 'ERROR')}: {err.get('message', '-')}\n"

    m = response["model_info"]
    c = response["clinical_report"]
    inp = c["inputs"]
    bc = c["body_composition"]
    cls = c["classifications"]
    bd = c["uncertainty_borderline"]

    sep = "=" * 72
    sub = "-" * 72
    lines = [
        sep,
        "         EvalFat AI — รายงานประเมินองค์ประกอบร่างกายทางการแพทย์",
        sep,
        f"โมเดลที่ใช้ : {m['model_name']} [{m['experiment_key']}] ({m['uncertainty_source']})",
        f"ข้อมูลผู้ใช้ : เพศ={inp['sex']} | อายุ={inp['age']:.0f} ปี | สูง={inp['height_cm']:.1f} ซม. | หนัก={inp['weight_kg']:.1f} กก.",
        f"สัดส่วนเอว : รอบเอว/พุง={inp['abdomen_cm']:.2f} ซม. | WHtR={inp['whtr']:.4f}",
        "",
        "[1] องค์ประกอบร่างกาย (Body Composition)",
        sub,
        f"  • % Body Fat (ไขมันสะสม)   : {bc['body_fat_pct']:.2f}%  (± {bc['body_fat_std_pct']:.2f}%)",
        f"  • ช่วงความไม่แน่นอน (±1 SD) : {bc['body_fat_range_68_pct'][0]:.2f}% – {bc['body_fat_range_68_pct'][1]:.2f}%",
        f"  • BMI (ดัชนีมวลกาย)        : {bc['bmi_kg_m2']:.2f} kg/m²",
        f"  • มวลไขมัน (Fat Mass)      : {bc['fat_mass_kg']:.2f} ± {bc['fat_mass_std_kg']:.2f} กก.",
        f"  • มวลไร้ไขมัน (FFM)        : {bc['ffm_kg']:.2f} กก. (กล้ามเนื้อ + กระดูก + น้ำ)",
        f"  • FMI (ดัชนีมวลไขมัน)      : {bc['fmi_kg_m2']:.2f} kg/m²",
        f"  • FFMI (ดัชนีมวลไร้ไขมัน)  : {bc['ffmi_kg_m2']:.2f} kg/m²  (FMI + FFMI = {bc['fmi_kg_m2'] + bc['ffmi_kg_m2']:.2f})",
        "",
        "[2] การแปลผลเทียบเกณฑ์มาตรฐานทางการแพทย์",
        sub,
        f"  • เกณฑ์ %BF (Gallagher {cls['gallagher_body_fat']['reference']}, อายุ {cls['gallagher_body_fat']['age_band']}): "
        f"{cls['gallagher_body_fat']['category_th']}",
        f"  • เกณฑ์ FMI (Kelly 2009)       : {cls['kelly_fmi']['category_th']}",
        f"  • รอบเอว (เกณฑ์เอเชีย)         : {cls['central_obesity']['abdomen_risk_th']}",
        f"  • WHtR (รอบเอว/ส่วนสูง)        : {cls['central_obesity']['whtr_risk_th']}",
        f"  • สรุปความเสี่ยงอ้วนลงพุง       : {cls['central_obesity']['overall_risk_th']}",
        "",
        "[3] การตรวจสอบกลุ่มคาบเกี่ยว (Uncertainty-Aware Borderline)",
        sub,
        f"  • สถานะคาบเกี่ยว (Borderline)  : {'ใช่ (YES)' if bd['is_borderline'] else 'ไม่ใช่ (NO)'} "
        f"-> {bd['overlapping_categories']}",
        f"  • คำอธิบาย (TH) : {bd['explanation_th']}",
        f"  • Note (EN)     : {bd['explanation_en']}",
    ]

    if c["warnings"]:
        lines.extend(["", "[4] คำเตือน (Warnings)", sub])
        for w in c["warnings"]:
            lines.append(f"  ⚠️ {w}")

    lines.extend(
        [
            "",
            "[ข้อจำกัดทางการแพทย์ / Medical Disclaimer]",
            f"  {c['medical_disclaimer']['th']}",
            sep,
        ]
    )
    return "\n".join(lines) + "\n"
