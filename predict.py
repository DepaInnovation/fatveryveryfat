"""
ไฟล์หลักสำหรับรันโมเดลทำนาย % Body Fat เปรียบเทียบ 2 โหมดพร้อมกัน
==================================================================
1. โหมดกรอกส่วนสูง–น้ำหนัก (Precision):
   - ใช้โมเดล NHANES DXA `model(new).joblib` (Age, Sex, BMI จริง, Abdomen_cm, WHtR)
   - คำนวณ Fat Mass (กก.), Lean Body Mass / FFM (กก.), FMI, FFMI และเกณฑ์คลินิกครบชุด
2. โหมดไม่ใช้ส่วนสูง–น้ำหนัก (Zero-Input):
   - ประเมิน BMI จากภาพด้วยระบบ Dual-Branch (`BMI_body` + `BMI_face` Late Fusion)
   - ส่งเข้าโมเดล NHANES DXA `zero_input` (Age, Sex, BMI_fused, WHtR) พร้อมรวม Error Propagation

บันทึกตารางเปรียบเทียบทั้ง 2 โหมดลง `results/test_N/prediction.txt`
และ `results/test_N/clinical_report.json`
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from calculate.cal_medic import (
    DEFAULT_VISION4_BAYESIAN_DIR,
    GallagherRefType,
    SexType,
    format_clinical_report_txt,
    predict_from_vision_output,
)
from calculate.cal_bmi import predict_zero_input

# ==========================================
# 👇 แก้ตั้งค่าตรงนี้แล้วกด Run ได้เลย 👇
# ==========================================
# เลือกโฟลเดอร์ผลวัดรูป:
#   "auto" -> ดึงจาก results/test_N ล่าสุดอัตโนมัติ
#   หรือระบุเอง เช่น "results/test_12"
INPUT_TEST_DIR = "auto"

# เพศและเกณฑ์อ้างอิง Gallagher (2000):
USER_SEX: SexType = "male"                  # "male" หรือ "female"
GALLAGHER_REF: GallagherRefType = "asian"   # "asian" (เกณฑ์เอเชีย) หรือ "standard" (เกณฑ์สากล)

# โฟลเดอร์โมเดล Precision ที่จะใช้ (None = ใช้ model(new).joblib อัตโนมัติ)
MODEL_DIR: Optional[str] = None
RESULTS_BASE_DIR = "results"
# ==========================================


def find_latest_test_dir(results_dir: Path) -> Path:
    """Find the highest-numbered `results/test_N` containing `result.json`."""
    if not results_dir.is_dir():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์ผลลัพธ์: {results_dir}")

    candidates: List[Tuple[int, Path]] = []
    for item in results_dir.iterdir():
        if item.is_dir() and item.name.startswith("test_"):
            suffix = item.name[len("test_"):]
            if suffix.isdigit() and (item / "result.json").is_file():
                candidates.append((int(suffix), item))

    if not candidates:
        raise FileNotFoundError(
            f"ไม่พบไฟล์ result.json ใน {results_dir}/test_* (กรุณารัน detect.py ก่อน)"
        )
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def _recover_weight_kg(vision_result: Dict[str, Any]) -> Optional[float]:
    """Recover weight_kg from BMI and user_height_cm stored in result.json."""
    ml_table = vision_result.get("ml_table") or {}
    features = vision_result.get("features") or {}
    bmi = ml_table.get("BMI")
    height_cm = features.get("user_height_cm")
    if bmi is not None and height_cm is not None and float(height_cm) > 0:
        return float(bmi) * ((float(height_cm) / 100.0) ** 2)
    return None


def _recover_image_paths(
    vision_result: Dict[str, Any],
    test_dir: Path,
) -> Tuple[Optional[str], Optional[str]]:
    """Recover front & side image paths from result.json or fallback to result.txt."""
    input_images = vision_result.get("input_images") or {}
    front = input_images.get("front")
    side = input_images.get("side")
    if front and side:
        return str(front), str(side)

    txt_path = test_dir / "result.txt"
    if txt_path.is_file():
        content = txt_path.read_text(encoding="utf-8", errors="ignore")
        m_front = re.search(r"รูปหน้าตรง\s*:\s*(.+)", content)
        m_side = re.search(r"รูปด้านข้าง\s*:\s*(.+)", content)
        if m_front:
            front = m_front.group(1).strip()
        if m_side:
            side = m_side.group(1).strip()
    return (str(front) if front else None), (str(side) if side else None)


def _resolve_posture_mode(vision_result: Dict[str, Any]) -> str:
    raw_mode = str(vision_result.get("mode", "standing")).lower()
    if "head" in raw_mode:
        return "hands_on_head"
    return "standing"


def _format_comparison_report(
    precision_res: Optional[Dict[str, Any]],
    zero_res: Optional[Dict[str, Any]],
    test_dir: Path,
) -> str:
    """Format side-by-side comparison table + detailed reports for both modes."""
    lines: List[str] = [
        "=" * 84,
        "   EvalFat AI — ตารางเปรียบเทียบผลทำนาย 2 โหมด (ใช้ สส./นน. vs ไม่ใช้ สส./นน.)",
        "=" * 84,
        f"โฟลเดอร์ทดสอบ : {test_dir}",
        "-" * 84,
        f"{'หัวข้อเปรียบเทียบ':<28} | {'โหมดใช้ สส./นน. (Precision)':<25} | {'โหมดไม่ใช้ สส./นน. (Zero-Input)':<25}",
        "-" * 84,
    ]

    def _p_val(getter, fallback: str = "-") -> str:
        if not precision_res or precision_res.get("status") != "success":
            return fallback
        try:
            val = getter(precision_res)
            return str(val) if val is not None else fallback
        except Exception:
            return fallback

    def _z_val(getter, fallback: str = "-") -> str:
        if not zero_res or zero_res.get("status") != "success":
            return fallback
        try:
            val = getter(zero_res)
            return str(val) if val is not None else fallback
        except Exception:
            return fallback

    p_bf = _p_val(lambda r: f"{r['clinical_report']['body_composition']['body_fat_pct']:.2f}% ± {r['clinical_report']['body_composition']['body_fat_std_pct']:.2f}%")
    z_bf = _z_val(lambda r: f"{r['prediction']['body_fat_pct']:.2f}% ± {r['prediction']['body_fat_std_total']:.2f}%")

    p_bmi = _p_val(lambda r: f"{r['clinical_report']['body_composition']['bmi_kg_m2']:.2f} (สูตรจริง)")
    z_bmi = _z_val(lambda r: f"{r['bmi_estimation']['bmi_fused']:.2f} ± {r['bmi_estimation']['bmi_std']:.2f} (จากภาพ)")

    p_whtr = _p_val(lambda r: f"{r['clinical_report']['inputs']['whtr']:.4f}")
    z_whtr = _z_val(lambda r: f"{r['features_used']['WHtR']:.4f}")

    p_abd = _p_val(lambda r: f"{r['clinical_report']['inputs']['abdomen_cm']:.2f} ซม.")
    z_abd = "ไม่ใช้ (ไร้หน่วย)"

    p_fat = _p_val(lambda r: f"{r['clinical_report']['body_composition']['fat_mass_kg']:.2f} ± {r['clinical_report']['body_composition']['fat_mass_std_kg']:.2f} กก.")
    z_fat = "ไม่คำนวณ (ไม่มีน้ำหนัก)"

    p_ffm = _p_val(lambda r: f"{r['clinical_report']['body_composition']['ffm_kg']:.2f} กก.")
    z_ffm = "ไม่คำนวณ (ไม่มีน้ำหนัก)"

    p_cat = _p_val(lambda r: r["clinical_report"]["classifications"]["gallagher_body_fat"]["category"])
    z_cat = _z_val(lambda r: r["clinical_risk"]["gallagher_category"])

    p_risk = _p_val(lambda r: r["clinical_report"]["classifications"]["central_obesity"]["whtr_risk"])
    z_risk = _z_val(lambda r: r["clinical_risk"]["whtr_risk"])

    rows = [
        ("% Body Fat (± std)", p_bf, z_bf),
        ("BMI (kg/m²)", p_bmi, z_bmi),
        ("WHtR (เอว/ส่วนสูง)", p_whtr, z_whtr),
        ("รอบเอว (Abdomen)", p_abd, z_abd),
        ("มวลไขมัน (Fat Mass)", p_fat, z_fat),
        ("มวลไร้ไขมัน (FFM)", p_ffm, z_ffm),
        ("เกณฑ์ %BF (Gallagher)", p_cat, z_cat),
        ("ความเสี่ยง WHtR", p_risk, z_risk),
    ]
    for label, v_p, v_z in rows:
        lines.append(f"{label:<28} | {v_p:<25} | {v_z:<25}")
    lines.append("-" * 84)

    # Difference summary when both succeeded
    if (
        precision_res
        and precision_res.get("status") == "success"
        and zero_res
        and zero_res.get("status") == "success"
    ):
        bf_p_num = float(precision_res["clinical_report"]["body_composition"]["body_fat_pct"])
        bf_z_num = float(zero_res["prediction"]["body_fat_pct"])
        bmi_p_num = float(precision_res["clinical_report"]["body_composition"]["bmi_kg_m2"])
        bmi_z_num = float(zero_res["bmi_estimation"]["bmi_fused"])
        bf_diff = bf_z_num - bf_p_num
        bmi_diff = bmi_z_num - bmi_p_num
        lines.append(
            f"ส่วนต่าง (Zero-Input - Precision) : %Body Fat = {bf_diff:+.2f}% | BMI = {bmi_diff:+.2f} kg/m²"
        )
    elif not precision_res or precision_res.get("status") != "success":
        lines.append("หมายเหตุ: ไม่มีค่าน้ำหนัก/ส่วนสูงใน result.json จึงรันเฉพาะโหมดไม่ใช้ สส./นน. (Zero-Input)")
    elif not zero_res or zero_res.get("status") != "success":
        err_msg = (zero_res or {}).get("error", {}).get("message", "ไม่พบไฟล์ภาพต้นฉบับ")
        lines.append(f"หมายเหตุ: โหมด Zero-Input ไม่สามารถรันได้ ({err_msg})")

    lines.append("=" * 84)

    # Detailed section: Mode 1 (Precision)
    if precision_res and precision_res.get("status") == "success":
        lines.append("\n[รายละเอียดโหมดที่ 1: ใช้ส่วนสูง–น้ำหนัก (Precision)]")
        lines.append(format_clinical_report_txt(precision_res))

    # Detailed section: Mode 2 (Zero-Input)
    if zero_res and zero_res.get("status") == "success":
        pred_z = zero_res["prediction"]
        bmi_z = zero_res["bmi_estimation"]
        cr_z = zero_res["clinical_risk"]
        lines.extend([
            "\n[รายละเอียดโหมดที่ 2: ไม่ใช้ส่วนสูง–น้ำหนัก (Zero-Input)]",
            "-" * 72,
            f"  • สถานะการผสาน BMI : {bmi_z['fusion_status']} (w_body={bmi_z['weights']['w_body']}, w_face={bmi_z['weights']['w_face']})",
            f"  • BMI จากภาพ      : {bmi_z['bmi_fused']:.2f} ± {bmi_z['bmi_std']:.2f} kg/m²",
            f"  • % Body Fat      : {pred_z['body_fat_pct']:.2f}% ± {pred_z['body_fat_std_total']:.2f}% "
            f"(โมเดล {pred_z['body_fat_std_model_only']:.2f}% + ความคลาดเคลื่อน BMI {pred_z['body_fat_std_from_bmi']:.2f}%)",
            f"  • ช่วงความไม่แน่นอน : {pred_z['body_fat_range_68_pct'][0]:.2f}% – {pred_z['body_fat_range_68_pct'][1]:.2f}%",
            f"  • เกณฑ์ Gallagher  : {cr_z['gallagher_category']} ({cr_z['gallagher_reference']}, อายุ {cr_z['gallagher_age_band']})",
            f"  • ความเสี่ยง WHtR   : {cr_z['whtr']:.4f} ({cr_z['whtr_risk']})",
            f"  • กลุ่มคาบเกี่ยว    : {'ใช่' if cr_z['borderline']['is_borderline'] else 'ไม่ใช่'} -> {cr_z['borderline']['overlapping_categories']}",
        ])
        z_warns = zero_res.get("warnings") or []
        if z_warns:
            lines.append("  • คำเตือน:")
            for w in z_warns:
                lines.append(f"      ⚠️ {w}")
        disclaimer_z = (
            zero_res.get("medical_disclaimer")
            or zero_res.get("disclaimer")
            or "ใช้เพื่อการคัดกรองเบื้องต้นเท่านั้น ไม่ใช่การวินิจฉัยทางการแพทย์ (Screening Only)"
        )
        lines.append(f"  • ข้อจำกัดทางการแพทย์: {disclaimer_z}")
        lines.append("-" * 72)

    return "\n".join(lines)


def main() -> None:
    test_dir = (
        find_latest_test_dir(Path(RESULTS_BASE_DIR))
        if INPUT_TEST_DIR == "auto"
        else Path(INPUT_TEST_DIR)
    )
    result_json_path = test_dir / "result.json"
    if not result_json_path.is_file():
        print(f"[ERROR] ไม่พบไฟล์: {result_json_path}")
        return

    with open(result_json_path, "r", encoding="utf-8") as f:
        vision_result = json.load(f)

    ml_table = vision_result.get("ml_table") or {}
    age_val = ml_table.get("Age")
    if age_val is None:
        print("[ERROR] ไม่พบค่าอายุ (Age) ใน result.json กรุณากรอก USER_AGE ใน detect.py แล้วรันใหม่")
        return

    # ------------------------------------------------------------------
    # โหมดที่ 1: ใช้ส่วนสูง + น้ำหนัก (Precision)
    # ------------------------------------------------------------------
    precision_res: Optional[Dict[str, Any]] = None
    weight_kg = _recover_weight_kg(vision_result)
    if weight_kg is not None:
        model_dir_path = Path(MODEL_DIR) if MODEL_DIR else DEFAULT_VISION4_BAYESIAN_DIR
        precision_res = predict_from_vision_output(
            vision_result=vision_result,
            weight_kg=weight_kg,
            sex=USER_SEX,
            gallagher_reference=GALLAGHER_REF,
            model_dir=model_dir_path if model_dir_path.is_dir() else None,
        )

    # ------------------------------------------------------------------
    # โหมดที่ 2: ไม่ใช้ส่วนสูง + น้ำหนัก (Zero-Input)
    # ------------------------------------------------------------------
    zero_res: Optional[Dict[str, Any]] = None
    front_img, side_img = _recover_image_paths(vision_result, test_dir)
    if front_img and side_img and Path(front_img).is_file() and Path(side_img).is_file():
        posture_mode = _resolve_posture_mode(vision_result)
        zero_res = predict_zero_input(
            front_image_path=front_img,
            side_image_path=side_img,
            age=float(age_val),
            sex=USER_SEX,
            posture_mode=posture_mode,  # type: ignore[arg-type]
            gallagher_reference=GALLAGHER_REF,
        )
    else:
        zero_res = {
            "status": "error",
            "error": {
                "code": "IMAGE_NOT_FOUND",
                "message": f"ไม่พบไฟล์ภาพต้นฉบับสำหรับโหมด Zero-Input (front={front_img}, side={side_img})",
            },
        }

    # ------------------------------------------------------------------
    # สรุปและบันทึกผลเทียบ 2 โหมด
    # ------------------------------------------------------------------
    comparison_summary: Dict[str, Any] = {}
    if (
        precision_res
        and precision_res.get("status") == "success"
        and zero_res
        and zero_res.get("status") == "success"
    ):
        bf_p = float(precision_res["clinical_report"]["body_composition"]["body_fat_pct"])
        bf_z = float(zero_res["prediction"]["body_fat_pct"])
        bmi_p = float(precision_res["clinical_report"]["body_composition"]["bmi_kg_m2"])
        bmi_z = float(zero_res["bmi_estimation"]["bmi_fused"])
        comparison_summary = {
            "precision_body_fat_pct": bf_p,
            "zero_input_body_fat_pct": bf_z,
            "body_fat_diff_zero_minus_precision": round(bf_z - bf_p, 2),
            "precision_bmi": bmi_p,
            "zero_input_bmi": bmi_z,
            "bmi_diff_zero_minus_precision": round(bmi_z - bmi_p, 2),
        }

    combined_json = {
        "status": "success" if (
            (precision_res and precision_res.get("status") == "success")
            or (zero_res and zero_res.get("status") == "success")
        ) else "error",
        "test_dir": str(test_dir),
        "comparison_summary": comparison_summary,
        "precision_mode": precision_res,
        "zero_input_mode": zero_res,
    }

    report_txt = _format_comparison_report(precision_res, zero_res, test_dir)
    pred_txt_path = test_dir / "prediction.txt"
    report_json_path = test_dir / "clinical_report.json"

    with open(pred_txt_path, "w", encoding="utf-8") as f:
        f.write(report_txt)
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(combined_json, f, ensure_ascii=False, indent=2)

    print(report_txt)
    print(f"\n✅ บันทึกรายงานเปรียบเทียบอ่านง่ายไว้ที่ : {pred_txt_path}")
    print(f"✅ บันทึก JSON เปรียบเทียบ 2 โหมดที่   : {report_json_path}")


if __name__ == "__main__":
    main()
