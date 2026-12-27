import csv
import json
from typing import Optional

from process.core import create_next_test_dir, format_result_summary_txt
from process.head import extract_body_features_hands_on_head
from process.stand import extract_body_features_standing

MODE = 1
FRONT_IMAGE = "Front-Side/IMG_4729.PNG"
SIDE_IMAGE = "Front-Side/IMG_4728.PNG"

USER_AGE: Optional[int] = 18
USER_HEIGHT_CM: Optional[float] = 172.0
USER_WEIGHT_KG: Optional[float] = 110.0

USE_DEPTH_V2 = True
RESULTS_BASE_DIR = "results"

ML_COLUMNS = [
    "Age", "Chest", "Abdomen", "Hip", "Thigh", "Biceps",
    "Forearm", "Wrist", "BMI", "WHtR", "Navy_BF", "Lean_Index",
]


if __name__ == "__main__":
    test_dir = create_next_test_dir(base_dir=RESULTS_BASE_DIR, prefix="test_")

    if MODE == 0:
        result = extract_body_features_standing(
            front_image_path=FRONT_IMAGE,
            side_image_path=SIDE_IMAGE,
            user_height_cm=USER_HEIGHT_CM,
            user_weight_kg=USER_WEIGHT_KG,
            user_age=USER_AGE,
            use_depth_v2=USE_DEPTH_V2,
            debug_output_dir=test_dir,
            debug_prefix="debug",
        )
    elif MODE == 1:
        result = extract_body_features_hands_on_head(
            front_image_path=FRONT_IMAGE,
            side_image_path=SIDE_IMAGE,
            user_height_cm=USER_HEIGHT_CM,
            user_weight_kg=USER_WEIGHT_KG,
            user_age=USER_AGE,
            use_depth_v2=USE_DEPTH_V2,
            debug_output_dir=test_dir,
            debug_prefix="debug",
        )
    else:
        raise ValueError(f"MODE ไม่ถูกต้อง: {MODE} (กรุณาใส่ 0 = ยืนตรง หรือ 1 = ยกมือจับหัว)")

    result["input_images"] = {
        "front": FRONT_IMAGE,
        "side": SIDE_IMAGE,
    }
    result_json_path = test_dir / "result.json"
    with open(result_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    summary_txt = format_result_summary_txt(
        result,
        front_image_path=FRONT_IMAGE,
        side_image_path=SIDE_IMAGE,
    )
    result_txt_path = test_dir / "result.txt"
    with open(result_txt_path, "w", encoding="utf-8") as f:
        f.write(summary_txt)

    ml_csv_path = test_dir / "ml_features.csv"
    ml_table = result.get("ml_table") or {}
    with open(ml_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ML_COLUMNS)
        writer.writeheader()
        writer.writerow({col: ml_table.get(col) for col in ML_COLUMNS})

    print(f"\n✅ บันทึกผลลัพธ์เรียบร้อยที่โฟลเดอร์: {test_dir}/")
    print(f"   - สรุปอ่านง่าย TXT : {result_txt_path}")
    print(f"   - ตาราง ML (CSV)   : {ml_csv_path}")
    print(f"   - ไฟล์ผลลัพธ์ JSON : {result_json_path}")
    if result.get("debug_files"):
        print(f"   - รูป MediaPipe    : {result['debug_files'].get('mediapipe_combined')}")
        print(f"   - รูปเส้นวัดสัดส่วน : {result['debug_files'].get('combined')}")
        if result["debug_files"].get("depth_map"):
            print(f"   - รูป Depth Map 3D : {result['debug_files'].get('depth_map')}")
    print("\n" + summary_txt)
