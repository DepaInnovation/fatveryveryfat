"""
ไฟล์หลักสำหรับรันโมเดลทำนาย % Body Fat พร้อมแปลผลทางการแพทย์ครบชุด
==================================================================
- โหลดโมเดล `BayesianRidge` ชุด `vision4_cleaned` เป็นค่าเริ่มต้น (รองรับค่าความไม่แน่นอน `± std`)
- ดึงผลล่าสุดจาก `results/test_N/result.json` อัตโนมัติเมื่อตั้ง `INPUT_TEST_DIR = "auto"`
- คำนวณหน่วยทางการแพทย์ครบ: BMI, Fat Mass (± std กก.), FFM (กก.), FMI, FFMI
- แปลผลเทียบตาราง Gallagher (2000), Kelly FMI (2009), Central Obesity และ Borderline Detection
- บันทึกผลลง `results/test_N/prediction.txt` (อ่านง่าย) และ `results/test_N/clinical_report.json` (พร้อมใช้กับ FastAPI)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

from calculate.calculate import (
    DEFAULT_VISION4_BAYESIAN_DIR,
    GallagherRefType,
    SexType,
    format_clinical_report_txt,
    predict_from_vision_output,
)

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

# โฟลเดอร์โมเดลที่จะใช้ (None = ใช้ BayesianRidge ชุด vision4_cleaned อัตโนมัติ)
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


def _recover_weight_kg(vision_result: dict) -> Optional[float]:
    """Recover weight_kg from BMI and user_height_cm stored in result.json."""
    ml_table = vision_result.get("ml_table") or {}
    features = vision_result.get("features") or {}
    bmi = ml_table.get("BMI")
    height_cm = features.get("user_height_cm")
    if bmi is not None and height_cm is not None and float(height_cm) > 0:
        return float(bmi) * ((float(height_cm) / 100.0) ** 2)
    return None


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

    weight_kg = _recover_weight_kg(vision_result)
    if weight_kg is None:
        print(
            "[ERROR] ไม่พบค่าน้ำหนัก/ส่วนสูง (BMI และ user_height_cm) ใน result.json\n"
            "กรุณากรอก USER_HEIGHT_CM และ USER_WEIGHT_KG ใน detect.py แล้วรันใหม่"
        )
        return

    model_dir_path = Path(MODEL_DIR) if MODEL_DIR else DEFAULT_VISION4_BAYESIAN_DIR
    response = predict_from_vision_output(
        vision_result=vision_result,
        weight_kg=weight_kg,
        sex=USER_SEX,
        gallagher_reference=GALLAGHER_REF,
        model_dir=model_dir_path if model_dir_path.is_dir() else None,
    )

    report_txt = format_clinical_report_txt(response)
    pred_txt_path = test_dir / "prediction.txt"
    report_json_path = test_dir / "clinical_report.json"

    with open(pred_txt_path, "w", encoding="utf-8") as f:
        f.write(report_txt)
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(response, f, ensure_ascii=False, indent=2)

    print(report_txt)
    print(f"✅ บันทึกรายงานอ่านง่ายไว้ที่ : {pred_txt_path}")
    print(f"✅ บันทึก JSON ทางการแพทย์ที่ : {report_json_path}")


if __name__ == "__main__":
    main()
