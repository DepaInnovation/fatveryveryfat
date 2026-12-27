"""
EvalFat AI — Vision-Only Biometric Pipeline (Hands-on-Head Mode)
=================================================================

โหมดสำหรับภาพถ่ายท่า **ยกมือประสานท้ายทอย / ยกมือพ้นระดับไหล่ (Hands on Head)**
- ตรวจเช็กตำแหน่งข้อมือ (Landmarks 15, 16) ว่าอยู่สูงกว่าระดับไหล่ (Landmarks 11, 12)
- วัดความกว้างจริงจากขอบซ้ายสุดถึงขวาสุดของ Segmentation Mask (ไม่มีแขนบังเอว)
- รองรับทั้งระบุส่วนสูง (`user_height_cm`) และไม่ระบุส่วนสูง (`None`)
- รองรับ Depth Anything V2 (`use_depth_v2=True`)

Required Packages:
------------------
pip install numpy opencv-python pillow mediapipe
pip install torch transformers  # เฉพาะเมื่อเปิดใช้ use_depth_v2=True
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

from process.core import (
    DEFAULT_BLUR_THRESHOLD,
    DEFAULT_MIN_DETECTION_CONFIDENCE,
    extract_body_features as _extract_hands_on_head,
)


def extract_body_features_hands_on_head(
    front_image_path: Union[str, Path],
    side_image_path: Union[str, Path],
    user_height_cm: Optional[float] = None,
    use_depth_v2: bool = False,
    *,
    user_weight_kg: Optional[float] = None,
    user_age: Optional[int] = None,
    min_detection_confidence: float = DEFAULT_MIN_DETECTION_CONFIDENCE,
    model_complexity: int = 2,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    reject_blurry: bool = False,
    debug_output_dir: Optional[Union[str, Path]] = None,
    debug_prefix: str = "hands_on_head_debug",
    raise_on_error: bool = False,
) -> Dict[str, Any]:
    """Extract body features from 2-view photos in Hands-on-Head posture."""
    result = _extract_hands_on_head(
        front_image_path=front_image_path,
        side_image_path=side_image_path,
        user_height_cm=user_height_cm,
        use_depth_v2=use_depth_v2,
        user_weight_kg=user_weight_kg,
        user_age=user_age,
        min_detection_confidence=min_detection_confidence,
        model_complexity=model_complexity,
        blur_threshold=blur_threshold,
        reject_blurry=reject_blurry,
        debug_output_dir=debug_output_dir,
        debug_prefix=debug_prefix,
        raise_on_error=raise_on_error,
    )
    result["mode"] = "hands_on_head"
    return result


# ===========================================================================
# 👇 แก้ที่อยู่รูปตรงนี้แล้วกด Run ได้เลย (สำหรับโหมดยกมือจับหัว) 👇
# ===========================================================================
DEFAULT_FRONT_IMAGE = "Front-Side/D003-1.jpg"
DEFAULT_SIDE_IMAGE = "Front-Side/D003-2.jpg"
DEFAULT_HEIGHT_CM: Optional[float] = None  # ใส่ None ถ้าไม่ระบุ หรือใส่ตัวเลข ซม. เช่น 170.0
DEFAULT_USE_DEPTH_V2 = False
DEFAULT_DEBUG_DIR = "debug_outputs_hands_on_head"
# ===========================================================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EvalFat AI — Hands-on-Head Posture Pipeline"
    )
    parser.add_argument("--front", default=DEFAULT_FRONT_IMAGE, help="Path to front-view image")
    parser.add_argument("--side", default=DEFAULT_SIDE_IMAGE, help="Path to side-view image")
    parser.add_argument(
        "--height",
        type=float,
        default=DEFAULT_HEIGHT_CM,
        help="Optional user height in cm",
    )
    parser.add_argument(
        "--use-depth-v2",
        action="store_true",
        default=DEFAULT_USE_DEPTH_V2,
        help="Enable Depth Anything V2 abdominal depth score",
    )
    parser.add_argument(
        "--debug-dir",
        default=DEFAULT_DEBUG_DIR,
        help="Directory to save debug overlay images",
    )
    args = parser.parse_args()

    output = extract_body_features_hands_on_head(
        front_image_path=args.front,
        side_image_path=args.side,
        user_height_cm=args.height,
        use_depth_v2=args.use_depth_v2,
        debug_output_dir=args.debug_dir,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
