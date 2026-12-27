"""
EvalFat AI — Automated Unit / Smoke Tests for Clinical Inference Pipeline
=========================================================================

ทดสอบ 4 เคสจำลอง + ตรวจสอบความสอดคล้องทางคณิตศาสตร์ (FMI + FFMI ≈ BMI):
1. เคสเกณฑ์ปกติ (Healthy)
2. เคสคาบเกี่ยว (Borderline — ช่วง ± std คร่อมเส้นแบ่งเกณฑ์ Gallagher)
3. เคสภาวะอ้วนและอ้วนลงพุง (Obese + Abdomen >= 90 cm + WHtR >= 0.50)
4. เคสค่าอยู่นอกช่วงข้อมูลเทรน (Age = 18 ปี, BMI สูงมาก) เพื่อตรวจว่าขึ้น warnings ถูกต้อง
"""

from __future__ import annotations

import json
import sys

from calculate.calculate import EvalFatClinicalPredictor, format_clinical_report_txt


def _assert_math_consistency(report: dict, case_name: str) -> None:
    bc = report["clinical_report"]["body_composition"]
    diff = abs((bc["fmi_kg_m2"] + bc["ffmi_kg_m2"]) - bc["bmi_kg_m2"])
    assert diff < 0.05, (
        f"[{case_name}] FMI + FFMI ({bc['fmi_kg_m2']} + {bc['ffmi_kg_m2']}) "
        f"!= BMI ({bc['bmi_kg_m2']}), diff={diff:.4f}"
    )
    assert "medical_disclaimer" in report["clinical_report"]
    assert report["clinical_report"]["medical_disclaimer"]["th"]
    assert report["clinical_report"]["medical_disclaimer"]["en"]


def run_all_tests() -> None:
    predictor = EvalFatClinicalPredictor()
    print(f"Loaded model: {predictor.config['model_name']} [{predictor.config['experiment_key']}]")
    print(f"Model path  : {predictor.model_path}\n")

    # ------------------------------------------------------------------
    # Case 1: Healthy (ชาย อายุ 28 สูง 175 นน. 66 รอบเอว 77 ซม. — ลีน/สมส่วน)
    # ------------------------------------------------------------------
    res_healthy = predictor.predict_clinical_report(
        age=28, weight_kg=66.0, height_cm=175.0, abdomen_cm=77.0,
        sex="male", gallagher_reference="standard",
    )
    _assert_math_consistency(res_healthy, "Case 1: Healthy")
    cat1 = res_healthy["clinical_report"]["classifications"]["gallagher_body_fat"]["category"]
    assert cat1 in ("Low", "Healthy"), f"Expected Healthy/Low, got {cat1}"
    assert res_healthy["clinical_report"]["classifications"]["central_obesity"]["overall_risk"] == "Normal"
    print(f"✅ Case 1 (Healthy) PASSED -> BF={res_healthy['clinical_report']['body_composition']['body_fat_pct']}% ({cat1})")

    # ------------------------------------------------------------------
    # Case 2: Borderline (ชาย อายุ 32 สูง 172 นน. 74 รอบเอว 92 ซม. — ช่วง ±std คร่อม 20% หรือ 25%)
    # ------------------------------------------------------------------
    res_borderline = predictor.predict_clinical_report(
        age=32, weight_kg=74.0, height_cm=172.0, abdomen_cm=92.0,
        sex="male", gallagher_reference="standard",
    )
    _assert_math_consistency(res_borderline, "Case 2: Borderline")
    bd2 = res_borderline["clinical_report"]["uncertainty_borderline"]
    assert bd2["is_borderline"] is True, f"Expected is_borderline=True, got {bd2}"
    assert len(bd2["overlapping_categories"]) >= 2
    print(
        f"✅ Case 2 (Borderline) PASSED -> BF={res_borderline['clinical_report']['body_composition']['body_fat_pct']}% "
        f"± {res_borderline['clinical_report']['body_composition']['body_fat_std_pct']}% | "
        f"overlapping={bd2['overlapping_categories']}"
    )

    # ------------------------------------------------------------------
    # Case 3: Obese + Central Obesity (ชาย อายุ 48 สูง 170 นน. 102 รอบเอว 114 ซม.)
    # ------------------------------------------------------------------
    res_obese = predictor.predict_clinical_report(
        age=48, weight_kg=102.0, height_cm=170.0, abdomen_cm=114.0,
        sex="male", gallagher_reference="asian",
    )
    _assert_math_consistency(res_obese, "Case 3: Obese")
    cls3 = res_obese["clinical_report"]["classifications"]
    assert cls3["gallagher_body_fat"]["category"] == "Obese", f"Expected Obese, got {cls3['gallagher_body_fat']}"
    assert cls3["central_obesity"]["abdomen_risk"] == "High Risk"
    assert cls3["central_obesity"]["whtr"] >= 0.50
    print(
        f"✅ Case 3 (Obese + Central Obesity) PASSED -> "
        f"BF={res_obese['clinical_report']['body_composition']['body_fat_pct']}% ({cls3['gallagher_body_fat']['category']}), "
        f"FMI={cls3['kelly_fmi']['fmi_kg_m2']} ({cls3['kelly_fmi']['category']}), "
        f"WHtR={cls3['central_obesity']['whtr']}"
    )

    # ------------------------------------------------------------------
    # Case 4: Out-of-Range Warnings (อายุ 18 ปี < 22 และ BMI สูงมาก > 39.08)
    # ------------------------------------------------------------------
    res_oor = predictor.predict_clinical_report(
        age=18, weight_kg=130.0, height_cm=170.0, abdomen_cm=130.0,
        sex="female", gallagher_reference="asian",
    )
    _assert_math_consistency(res_oor, "Case 4: Out-of-Range")
    warns4 = res_oor["clinical_report"]["warnings"]
    assert len(warns4) >= 3, f"Expected multiple out-of-range/sex warnings, got {warns4}"
    print(f"✅ Case 4 (Out-of-Range & Sex Warnings) PASSED -> {len(warns4)} warnings triggered")

    print("\n" + "=" * 72)
    print("ตัวอย่างรายงานภาษาไทย (Case 2 — Borderline):")
    print("=" * 72)
    print(format_clinical_report_txt(res_borderline))

    print("=" * 72)
    print("ตัวอย่าง JSON ผลลัพธ์ (Case 2 — Borderline, พร้อมส่งต่อ FastAPI):")
    print("=" * 72)
    print(json.dumps(res_borderline, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        run_all_tests()
        print("\n🎉 ALL 4 CLINICAL PIPELINE TESTS PASSED!")
    except AssertionError as exc:
        print(f"\n❌ TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
