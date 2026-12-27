"""
EvalFat AI — Vision-Only Biometric Pipeline (Standing Straight / Arms-Down Mode)
================================================================================

โหมดสำหรับภาพถ่ายท่า **ยืนตรงแขนแนบลำตัว (Standing Straight)**
- ตรวจเช็กท่ายืนตรง (ข้อมืออยู่ต่ำกว่าระดับไหล่ และลำตัวตั้งตรง)
- **Torso-Isolated Width Extraction (ภาพหน้าตรง):** แยกเฉพาะช่วงลำตัวตรงกลาง
  ออกจากแขนสองข้างที่ห้อยลงมา (ตัดช่องว่างและแขนออกอัตโนมัติ + ใช้พิกัดศอก/ข้อมือ
  กันแขนแนบชิดลำตัว) ทำให้ได้ความกว้างเอวและสะโพกจริงโดยไม่รวมแขน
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
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from process.core import (
    DEFAULT_BLUR_THRESHOLD,
    DEFAULT_MIN_DETECTION_CONFIDENCE,
    DEFAULT_SEGMENTATION_THRESHOLD,
    DEFAULT_VISIBILITY_THRESHOLD,
    DEPTH_WAIST_BAND_HALF_PX,
    LM_LEFT_HIP,
    LM_LEFT_SHOULDER,
    LM_LEFT_WRIST,
    LM_RIGHT_HIP,
    LM_RIGHT_SHOULDER,
    LM_RIGHT_WRIST,
    WAIST_RATIO_FROM_SHOULDER,
    HorizontalSpan,
    ImageQualityError,
    PoseNotDetectedError,
    SegmentationError,
    ViewAnalysis,
    VisionPipelineError,
    _UnifiedPoseDetector,
    _get_landmark_y,
    assess_image_sharpness,
    clean_segmentation_mask,
    compute_anthropometric_ml_table,
    compute_elliptical_area,
    compute_v_taper_ratio,
    estimate_abdominal_depth_v2_with_map,
    extract_silhouette_span,
    load_image_with_exif,
    pixels_to_cm,
    save_depth_map_overlay,
    save_mediapipe_overlays,
)

# Additional MediaPipe Landmark indices for elbows (arm exclusion in standing mode)
LM_LEFT_ELBOW = 13
LM_RIGHT_ELBOW = 14


# ---------------------------------------------------------------------------
# Standing Straight Posture Check & Torso-Isolated Measurement
# ---------------------------------------------------------------------------
def check_standing_straight(
    landmarks: Any,
    view_name: str,
    visibility_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
) -> Tuple[bool, str]:
    """Verify standing-straight posture (wrists below shoulders, body upright).

    Note: In image coordinates, Y increases downward, so "below" means larger Y.
    """
    l_sh, r_sh = landmarks[LM_LEFT_SHOULDER], landmarks[LM_RIGHT_SHOULDER]
    l_wr, r_wr = landmarks[LM_LEFT_WRIST], landmarks[LM_RIGHT_WRIST]

    if view_name == "front":
        left_down = l_wr.y > l_sh.y
        right_down = r_wr.y > r_sh.y
        passed = bool(left_down and right_down)
        if passed:
            return True, "ยืนตรงแขนแนบลำตัวทั้งสองข้างในภาพหน้าตรง (ผ่าน)"
        raised = []
        if not left_down:
            raised.append("ข้อมือซ้าย")
        if not right_down:
            raised.append("ข้อมือขวา")
        return False, f"ตรวจพบ {'และ'.join(raised)} ยกสูงกว่าไหล่ในภาพหน้าตรง (ไม่ใช่ท่ายืนตรง)"

    checks: List[Tuple[str, bool]] = []
    if l_wr.visibility >= visibility_threshold and l_sh.visibility >= visibility_threshold:
        checks.append(("ข้อมือซ้าย", l_wr.y > l_sh.y))
    if r_wr.visibility >= visibility_threshold and r_sh.visibility >= visibility_threshold:
        checks.append(("ข้อมือขวา", r_wr.y > r_sh.y))

    if not checks:
        passed = bool(0.5 * (l_wr.y + r_wr.y) > 0.5 * (l_sh.y + r_sh.y))
        detail = (
            "ยืนตรงแขนแนบลำตัวในภาพด้านข้าง (ผ่าน)"
            if passed
            else "แขนยกสูงกว่าไหล่ในภาพด้านข้าง"
        )
        return passed, detail

    passed = all(ok for _, ok in checks)
    if passed:
        return True, "ยืนตรงแขนแนบลำตัวในภาพด้านข้าง (ผ่าน)"
    raised = [name for name, ok in checks if not ok]
    return False, f"ตรวจพบ {'และ'.join(raised)} ยกสูงกว่าไหล่ในภาพด้านข้าง"


def _find_contiguous_runs(row_mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return list of (x_start, x_end) inclusive for every contiguous foreground run."""
    xs = np.flatnonzero(row_mask > 0)
    if xs.size == 0:
        return []
    breaks = np.where(np.diff(xs) > 1)[0]
    starts = np.r_[xs[0], xs[breaks + 1]]
    ends = np.r_[xs[breaks], xs[-1]]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _interpolate_arm_x_at_y(
    landmarks: Any,
    sh_idx: int,
    el_idx: int,
    wr_idx: int,
    target_y: int,
    img_w: int,
    img_h: int,
    visibility_threshold: float = 0.4,
) -> Optional[int]:
    """Interpolate arm centerline X coordinate at target_y along shoulder->elbow->wrist."""
    sh, el, wr = landmarks[sh_idx], landmarks[el_idx], landmarks[wr_idx]
    segments = [
        (sh, el),
        (el, wr),
    ]
    for p1, p2 in segments:
        if (
            float(getattr(p1, "visibility", 1.0)) < visibility_threshold
            or float(getattr(p2, "visibility", 1.0)) < visibility_threshold
        ):
            continue
        y1, y2 = float(p1.y) * img_h, float(p2.y) * img_h
        if min(y1, y2) <= target_y <= max(y1, y2) and abs(y2 - y1) > 1e-3:
            t = (target_y - y1) / (y2 - y1)
            x1, x2 = float(p1.x) * img_w, float(p2.x) * img_w
            return int(round(x1 + t * (x2 - x1)))
    return None


def extract_torso_span_standing(
    binary_mask: np.ndarray,
    y_coord: int,
    x_center: int,
    height_px: float,
    cm_per_px: Optional[float] = None,
    left_arm_x: Optional[int] = None,
    right_arm_x: Optional[int] = None,
    band_half_height: int = 2,
) -> HorizontalSpan:
    """Measure ONLY the torso width in front-view standing posture (excluding hanging arms).

    1. Finds all contiguous foreground runs along each row in [y - band, y + band].
    2. Selects the run containing the torso centerline `x_center` (automatically
       excluding arms whenever there is any gap between torso and arms).
    3. If an arm touches the torso (no gap), clamps the outer edge at the arm's
       centerline X coordinate so the arm width does not inflate the waist/hip.
    """
    h, _ = binary_mask.shape
    y_min = max(0, y_coord - band_half_height)
    y_max = min(h - 1, y_coord + band_half_height)

    x_lefts: List[int] = []
    x_rights: List[int] = []
    widths: List[float] = []

    for row_idx in range(y_min, y_max + 1):
        runs = _find_contiguous_runs(binary_mask[row_idx])
        if not runs:
            continue

        # เลือกช่วง foreground ที่คร่อมแนวกลางลำตัว (x_center)
        chosen: Optional[Tuple[int, int]] = None
        for s, e in runs:
            if s <= x_center <= e:
                chosen = (s, e)
                break
        if chosen is None:
            chosen = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - x_center))

        xl, xr = chosen

        # Fallback: หากแขนแนบติดลำตัวจนไม่มีช่องว่าง ให้จำกัดขอบไม่ให้เลยแนวแขน
        if left_arm_x is not None and left_arm_x < x_center - 10 and xl < left_arm_x:
            xl = left_arm_x
        if right_arm_x is not None and right_arm_x > x_center + 10 and xr > right_arm_x:
            xr = right_arm_x

        if xr > xl:
            x_lefts.append(xl)
            x_rights.append(xr)
            widths.append(float(xr - xl + 1))

    if not widths:
        raise SegmentationError(
            f"ไม่พบช่วงลำตัวใน segmentation_mask ที่ระดับความสูง y={y_coord}"
        )

    width_px = float(np.median(widths))
    x_left = int(round(float(np.median(x_lefts))))
    x_right = int(round(float(np.median(x_rights))))
    width_ratio = width_px / height_px
    width_cm = (width_px * cm_per_px) if cm_per_px is not None else None

    return HorizontalSpan(
        y=y_coord,
        x_left=x_left,
        x_right=x_right,
        width_px=width_px,
        width_ratio=width_ratio,
        width_cm=width_cm,
    )


def analyze_single_view_standing(
    image_rgb: np.ndarray,
    user_height_cm: Optional[float],
    view_name: str,
    pose_detector: _UnifiedPoseDetector,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    segmentation_threshold: float = DEFAULT_SEGMENTATION_THRESHOLD,
    reject_blurry: bool = False,
) -> ViewAnalysis:
    """Analyze one view in standing-straight (arms-down) posture."""
    img_h, img_w = image_rgb.shape[:2]

    blur_score, is_blurry = assess_image_sharpness(image_rgb, blur_threshold=blur_threshold)
    if reject_blurry and is_blurry:
        raise ImageQualityError(
            f"ภาพมุม {view_name} ไม่คมชัดเพียงพอ (blur_score={blur_score:.1f} < {blur_threshold})"
        )

    landmarks, raw_mask = pose_detector.detect(image_rgb)
    if landmarks is None:
        raise PoseNotDetectedError(
            f"ตรวจไม่พบร่างกายในภาพมุม {view_name} กรุณาตรวจสอบแสงและให้เห็นร่างกายเต็มตัว"
        )

    binary_mask = clean_segmentation_mask(raw_mask, threshold=segmentation_threshold)

    fg_rows = np.flatnonzero(binary_mask.any(axis=1))
    if fg_rows.size == 0:
        raise SegmentationError(f"ไม่สามารถวัดความสูงจาก Mask ในภาพมุม {view_name} ได้")

    y_top = int(fg_rows[0])
    y_bottom = int(fg_rows[-1])
    height_px = float(y_bottom - y_top + 1)
    if height_px < 50.0:
        raise SegmentationError(
            f"สัดส่วนตัวบุคคลในภาพมุม {view_name} เล็กเกินไป (H_px={height_px:.1f})"
        )

    cm_per_px: Optional[float] = (
        (user_height_cm / height_px) if user_height_cm is not None else None
    )

    y_shoulder = _get_landmark_y(landmarks, (LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER), img_h)
    y_hip = _get_landmark_y(landmarks, (LM_LEFT_HIP, LM_RIGHT_HIP), img_h)
    if y_hip <= y_shoulder:
        raise PoseNotDetectedError(
            f"ตำแหน่งไหล่ (y={y_shoulder}) และสะโพก (y={y_hip}) ในภาพมุม {view_name} ผิดปกติ"
        )

    y_waist = int(round(y_shoulder + WAIST_RATIO_FROM_SHOULDER * (y_hip - y_shoulder)))
    y_waist = int(np.clip(y_waist, 0, img_h - 1))

    if view_name == "front":
        # แนวกลางลำตัวสำหรับแยกช่วงลำตัวออกจากแขนในภาพหน้าตรง
        sh_cx = 0.5 * (landmarks[LM_LEFT_SHOULDER].x + landmarks[LM_RIGHT_SHOULDER].x) * img_w
        hip_cx = 0.5 * (landmarks[LM_LEFT_HIP].x + landmarks[LM_RIGHT_HIP].x) * img_w
        waist_cx = int(round(sh_cx + WAIST_RATIO_FROM_SHOULDER * (hip_cx - sh_cx)))
        hip_cx_int = int(round(hip_cx))

        def _arm_bounds(target_y: int, cx: int) -> Tuple[Optional[int], Optional[int]]:
            ax1 = _interpolate_arm_x_at_y(
                landmarks, LM_LEFT_SHOULDER, LM_LEFT_ELBOW, LM_LEFT_WRIST, target_y, img_w, img_h
            )
            ax2 = _interpolate_arm_x_at_y(
                landmarks, LM_RIGHT_SHOULDER, LM_RIGHT_ELBOW, LM_RIGHT_WRIST, target_y, img_w, img_h
            )
            left_bound: Optional[int] = None
            right_bound: Optional[int] = None
            for ax in (ax1, ax2):
                if ax is None:
                    continue
                if ax < cx:
                    left_bound = ax if left_bound is None else max(left_bound, ax)
                elif ax > cx:
                    right_bound = ax if right_bound is None else min(right_bound, ax)
            return left_bound, right_bound

        w_left_arm, w_right_arm = _arm_bounds(y_waist, waist_cx)
        h_left_arm, h_right_arm = _arm_bounds(y_hip, hip_cx_int)

        shoulder_span = extract_silhouette_span(binary_mask, y_shoulder, height_px, cm_per_px)
        waist_span = extract_torso_span_standing(
            binary_mask, y_waist, waist_cx, height_px, cm_per_px, w_left_arm, w_right_arm
        )
        hip_span = extract_torso_span_standing(
            binary_mask, y_hip, hip_cx_int, height_px, cm_per_px, h_left_arm, h_right_arm
        )
    else:
        # ภาพด้านข้าง: วัดขอบหน้าสุด-หลังสุดตามปกติ
        shoulder_span = extract_silhouette_span(binary_mask, y_shoulder, height_px, cm_per_px)
        waist_span = extract_silhouette_span(binary_mask, y_waist, height_px, cm_per_px)
        hip_span = extract_silhouette_span(binary_mask, y_hip, height_px, cm_per_px)

    standing_ok, standing_detail = check_standing_straight(landmarks, view_name=view_name)

    key_indices = {
        "left_shoulder": LM_LEFT_SHOULDER,
        "right_shoulder": LM_RIGHT_SHOULDER,
        "left_elbow": LM_LEFT_ELBOW,
        "right_elbow": LM_RIGHT_ELBOW,
        "left_wrist": LM_LEFT_WRIST,
        "right_wrist": LM_RIGHT_WRIST,
        "left_hip": LM_LEFT_HIP,
        "right_hip": LM_RIGHT_HIP,
    }
    key_landmarks_px: Dict[str, Tuple[int, int, float]] = {}
    for name, idx in key_indices.items():
        lm = landmarks[idx]
        px_x = int(np.clip(round(float(lm.x) * img_w), 0, img_w - 1))
        px_y = int(np.clip(round(float(lm.y) * img_h), 0, img_h - 1))
        key_landmarks_px[name] = (px_x, px_y, float(getattr(lm, "visibility", 1.0)))

    all_landmarks_px: List[Tuple[int, int, float]] = [
        (
            int(np.clip(round(float(lm.x) * img_w), 0, img_w - 1)),
            int(np.clip(round(float(lm.y) * img_h), 0, img_h - 1)),
            float(getattr(lm, "visibility", 1.0)),
        )
        for lm in landmarks
    ]

    return ViewAnalysis(
        view_name=view_name,
        image_width=img_w,
        image_height=img_h,
        binary_mask=binary_mask,
        y_top=y_top,
        y_bottom=y_bottom,
        height_px=height_px,
        cm_per_px=cm_per_px,
        shoulder=shoulder_span,
        waist=waist_span,
        hip=hip_span,
        hands_on_head_passed=standing_ok,
        hands_on_head_detail=standing_detail,
        blur_score=blur_score,
        is_blurry=is_blurry,
        key_landmarks_px=key_landmarks_px,
        all_landmarks_px=all_landmarks_px,
    )


# ---------------------------------------------------------------------------
# Debug Overlay (Standing Straight Badge)
# ---------------------------------------------------------------------------
def render_debug_overlay_standing(
    image_rgb: np.ndarray,
    analysis: ViewAnalysis,
    user_height_cm: Optional[float] = None,
    title: Optional[str] = None,
) -> np.ndarray:
    """Render debug overlay with Standing Straight posture badge and torso-only lines."""
    canvas = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    img_h, img_w = canvas.shape[:2]

    mask_color = np.zeros_like(canvas, dtype=np.uint8)
    mask_color[analysis.binary_mask == 1] = (180, 220, 60)
    canvas = cv2.addWeighted(canvas, 0.72, mask_color, 0.28, 0)

    scale_factor = max(0.5, min(1.4, img_w / 900.0))
    line_thick = max(2, int(round(3 * scale_factor)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65 * scale_factor
    font_thick = max(1, int(round(2 * scale_factor)))

    def _draw_label(
        text: str,
        x: int,
        y: int,
        bg_bgr: Tuple[int, int, int],
        align_right: bool = False,
    ) -> None:
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_thick)
        pad = max(4, int(6 * scale_factor))
        raw_x = (img_w - tw - pad - x) if align_right else x
        tx = int(np.clip(raw_x, pad, max(pad, img_w - tw - 2 * pad)))
        ty = int(np.clip(y, th + 2 * pad, img_h - baseline - pad))
        cv2.rectangle(
            canvas,
            (tx - pad, ty - th - pad),
            (tx + tw + pad, ty + baseline + pad),
            bg_bgr,
            thickness=-1,
        )
        cv2.putText(
            canvas, text, (tx, ty), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA
        )

    bar_x = max(20, int(0.05 * img_w))
    height_color = (255, 200, 0)
    tick = max(8, int(12 * scale_factor))
    cv2.line(canvas, (bar_x, analysis.y_top), (bar_x, analysis.y_bottom), height_color, line_thick)
    cv2.line(canvas, (bar_x - tick, analysis.y_top), (bar_x + tick, analysis.y_top), height_color, line_thick)
    cv2.line(canvas, (bar_x - tick, analysis.y_bottom), (bar_x + tick, analysis.y_bottom), height_color, line_thick)

    height_label = (
        f"H: {user_height_cm:.1f} cm ({analysis.height_px:.0f} px)"
        if user_height_cm is not None
        else f"H: {analysis.height_px:.0f} px"
    )

    measurements = [
        ("Shoulder", analysis.shoulder, (255, 140, 0)),
        ("Waist", analysis.waist, (0, 60, 255)),
        ("Hip", analysis.hip, (200, 0, 200)),
    ]
    legend_rows: List[Tuple[str, Tuple[int, int, int]]] = [
        (height_label, (140, 100, 0)),
    ]
    for label, span, color in measurements:
        cv2.line(canvas, (span.x_left, span.y), (span.x_right, span.y), color, line_thick)
        cv2.line(canvas, (span.x_left, span.y - tick), (span.x_left, span.y + tick), color, line_thick)
        cv2.line(canvas, (span.x_right, span.y - tick), (span.x_right, span.y + tick), color, line_thick)
        if span.width_cm is not None:
            text = f"{label}: {span.width_cm:.1f} cm ({span.width_px:.0f} px)"
        else:
            text = f"{label}: {span.width_ratio:.3f}H ({span.width_px:.0f} px)"
        legend_rows.append((text, color))

    # ย้ายป้ายตัวเลขทั้งหมดมาไว้ที่มุมล่างขวา จะได้เห็นเส้นวัดและแถบส่วนสูงชัดเจน
    row_step = int(38 * scale_factor)
    margin_right = 16
    bottom_y = img_h - int(18 * scale_factor)
    for idx, (text, bg_color) in enumerate(reversed(legend_rows)):
        _draw_label(text, margin_right, bottom_y - idx * row_step, bg_color, align_right=True)

    for name, (lx, ly, vis) in analysis.key_landmarks_px.items():
        if vis < 0.3:
            continue
        dot_color = (0, 255, 0) if "wrist" in name else (0, 255, 255)
        cv2.circle(canvas, (lx, ly), max(5, int(7 * scale_factor)), dot_color, -1)

    header_text = title or f"STANDING MODE | View: {analysis.view_name.upper()}"
    _draw_label(header_text, margin_right, int(34 * scale_factor), (40, 40, 40), align_right=True)

    badge_text = (
        "Standing Straight: PASS" if analysis.hands_on_head_passed else "Standing Straight: FAIL"
    )
    badge_color = (40, 150, 40) if analysis.hands_on_head_passed else (30, 30, 210)
    _draw_label(badge_text, margin_right, int(72 * scale_factor), badge_color, align_right=True)

    return canvas


def save_debug_overlays_standing(
    front_rgb: np.ndarray,
    side_rgb: np.ndarray,
    front_analysis: ViewAnalysis,
    side_analysis: ViewAnalysis,
    user_height_cm: Optional[float],
    output_dir: Union[str, Path],
    prefix: str = "standing_debug",
) -> Dict[str, str]:
    """Save front, side, and combined debug overlay images for standing mode."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    front_overlay = render_debug_overlay_standing(
        front_rgb, front_analysis, user_height_cm, title="FRONT VIEW (STANDING)"
    )
    side_overlay = render_debug_overlay_standing(
        side_rgb, side_analysis, user_height_cm, title="SIDE VIEW (STANDING)"
    )

    front_file = out_path / f"{prefix}_front.jpg"
    side_file = out_path / f"{prefix}_side.jpg"
    combined_file = out_path / f"{prefix}_combined.jpg"

    cv2.imwrite(str(front_file), front_overlay)
    cv2.imwrite(str(side_file), side_overlay)

    target_h = min(front_overlay.shape[0], side_overlay.shape[0])
    f_resized = cv2.resize(
        front_overlay,
        (max(1, int(front_overlay.shape[1] * target_h / front_overlay.shape[0])), target_h),
        interpolation=cv2.INTER_AREA,
    )
    s_resized = cv2.resize(
        side_overlay,
        (max(1, int(side_overlay.shape[1] * target_h / side_overlay.shape[0])), target_h),
        interpolation=cv2.INTER_AREA,
    )
    cv2.imwrite(str(combined_file), np.hstack([f_resized, s_resized]))

    mp_files = save_mediapipe_overlays(
        front_rgb=front_rgb,
        side_rgb=side_rgb,
        front_analysis=front_analysis,
        side_analysis=side_analysis,
        output_dir=out_path,
    )

    return {
        "front": str(front_file),
        "side": str(side_file),
        "combined": str(combined_file),
        **mp_files,
    }


# ---------------------------------------------------------------------------
# Main Entry Point (Standing Straight Mode)
# ---------------------------------------------------------------------------
def extract_body_features_standing(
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
    debug_prefix: str = "standing_debug",
    raise_on_error: bool = False,
) -> Dict[str, Any]:
    """Extract body features from 2-view photos in Standing Straight (arms-down) posture."""
    try:
        height_cm: Optional[float] = None
        if user_height_cm is not None:
            if not isinstance(user_height_cm, (int, float)) or user_height_cm <= 0:
                raise VisionPipelineError(
                    f"ค่าส่วนสูง user_height_cm ต้องมากกว่า 0 (ได้รับ {user_height_cm})",
                    code="INVALID_INPUT",
                )
            height_cm = float(user_height_cm)

        front_rgb = load_image_with_exif(front_image_path)
        side_rgb = load_image_with_exif(side_image_path)

        with _UnifiedPoseDetector(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
        ) as pose_detector:
            front_res = analyze_single_view_standing(
                image_rgb=front_rgb,
                user_height_cm=height_cm,
                view_name="front",
                pose_detector=pose_detector,
                blur_threshold=blur_threshold,
                reject_blurry=reject_blurry,
            )
            side_res = analyze_single_view_standing(
                image_rgb=side_rgb,
                user_height_cm=height_cm,
                view_name="side",
                pose_detector=pose_detector,
                blur_threshold=blur_threshold,
                reject_blurry=reject_blurry,
            )

        waist_to_height_front = front_res.waist.width_ratio
        waist_to_height_side = side_res.waist.width_ratio
        shoulder_to_height = front_res.shoulder.width_ratio
        hip_to_height = front_res.hip.width_ratio
        waist_depth_to_width_ratio = (
            waist_to_height_side / waist_to_height_front
            if waist_to_height_front > 0
            else 0.0
        )
        normalized_elliptical_area = (
            (math.pi / 4.0) * waist_to_height_front * waist_to_height_side
        )
        v_taper_ratio = compute_v_taper_ratio(front_res.shoulder.width_px, front_res.hip.width_px)

        w_front_cm: Optional[float] = None
        w_side_cm: Optional[float] = None
        w_shoulder_cm: Optional[float] = None
        w_hip_cm: Optional[float] = None
        area_cm2: Optional[float] = None
        area_m2: Optional[float] = None

        if height_cm is not None:
            w_front_cm = pixels_to_cm(front_res.waist.width_px, front_res.height_px, height_cm)
            w_side_cm = pixels_to_cm(side_res.waist.width_px, side_res.height_px, height_cm)
            w_shoulder_cm = pixels_to_cm(front_res.shoulder.width_px, front_res.height_px, height_cm)
            w_hip_cm = pixels_to_cm(front_res.hip.width_px, front_res.height_px, height_cm)
            area_cm2, area_m2 = compute_elliptical_area(w_front_cm, w_side_cm)

        abdominal_depth_score: Optional[float] = None
        depth_norm_map: Optional[np.ndarray] = None
        if use_depth_v2:
            abdominal_depth_score, depth_norm_map = estimate_abdominal_depth_v2_with_map(
                image_rgb=front_rgb,
                binary_mask=front_res.binary_mask,
                y_waist=front_res.waist.y,
                band_half_px=DEPTH_WAIST_BAND_HALF_PX,
            )

        warnings: List[str] = []
        if not front_res.hands_on_head_passed:
            warnings.append(front_res.hands_on_head_detail)
        if not side_res.hands_on_head_passed:
            warnings.append(side_res.hands_on_head_detail)
        if front_res.is_blurry:
            warnings.append(
                f"ภาพหน้าตรงอาจไม่คมชัด (blur_score={front_res.blur_score:.1f} < {blur_threshold})"
            )
        if side_res.is_blurry:
            warnings.append(
                f"ภาพด้านข้างอาจไม่คมชัด (blur_score={side_res.blur_score:.1f} < {blur_threshold})"
            )

        debug_files: Optional[Dict[str, str]] = None
        if debug_output_dir is not None:
            debug_files = save_debug_overlays_standing(
                front_rgb=front_rgb,
                side_rgb=side_rgb,
                front_analysis=front_res,
                side_analysis=side_res,
                user_height_cm=height_cm,
                output_dir=debug_output_dir,
                prefix=debug_prefix,
            )
            if depth_norm_map is not None and abdominal_depth_score is not None:
                debug_files["depth_map"] = save_depth_map_overlay(
                    image_rgb=front_rgb,
                    depth_norm=depth_norm_map,
                    binary_mask=front_res.binary_mask,
                    y_waist=front_res.waist.y,
                    band_half_px=DEPTH_WAIST_BAND_HALF_PX,
                    abdominal_depth_score=abdominal_depth_score,
                    output_dir=debug_output_dir,
                )

        ml_table = compute_anthropometric_ml_table(
            front_res=front_res,
            side_res=side_res,
            user_height_cm=height_cm,
            user_weight_kg=user_weight_kg,
            user_age=user_age,
        )

        return {
            "status": "success",
            "mode": "standing_straight",
            "error": None,
            "warnings": warnings,
            "ml_table": ml_table,
            "features": {
                "user_height_cm": round(height_cm, 4) if height_cm is not None else None,
                "waist_to_height_front": round(waist_to_height_front, 6),
                "waist_to_height_side": round(waist_to_height_side, 6),
                "shoulder_to_height": round(shoulder_to_height, 6),
                "hip_to_height": round(hip_to_height, 6),
                "waist_depth_to_width_ratio": round(waist_depth_to_width_ratio, 6),
                "normalized_elliptical_area": round(normalized_elliptical_area, 6),
                "v_taper_ratio": round(v_taper_ratio, 4),
                "w_front_cm": round(w_front_cm, 4) if w_front_cm is not None else None,
                "w_side_cm": round(w_side_cm, 4) if w_side_cm is not None else None,
                "w_shoulder_cm": round(w_shoulder_cm, 4) if w_shoulder_cm is not None else None,
                "w_hip_cm": round(w_hip_cm, 4) if w_hip_cm is not None else None,
                "elliptical_area_cm2": round(area_cm2, 4) if area_cm2 is not None else None,
                "elliptical_area_m2": round(area_m2, 6) if area_m2 is not None else None,
                "abdominal_depth_score": (
                    round(abdominal_depth_score, 6)
                    if abdominal_depth_score is not None
                    else None
                ),
            },
            "quality_checks": {
                "standing_straight_passed": bool(
                    front_res.hands_on_head_passed and side_res.hands_on_head_passed
                ),
                "standing_straight_front": front_res.hands_on_head_passed,
                "standing_straight_side": side_res.hands_on_head_passed,
                "standing_straight_front_detail": front_res.hands_on_head_detail,
                "standing_straight_side_detail": side_res.hands_on_head_detail,
                "front_blur_score": round(front_res.blur_score, 2),
                "side_blur_score": round(side_res.blur_score, 2),
                "front_is_blurry": front_res.is_blurry,
                "side_is_blurry": side_res.is_blurry,
            },
            "raw_measurements": {
                "front": {
                    "image_size_wh": [front_res.image_width, front_res.image_height],
                    "H_px": round(front_res.height_px, 2),
                    "W_shoulder_px": round(front_res.shoulder.width_px, 2),
                    "W_front_px": round(front_res.waist.width_px, 2),
                    "W_hip_px": round(front_res.hip.width_px, 2),
                    "y_shoulder": front_res.shoulder.y,
                    "y_waist": front_res.waist.y,
                    "y_hip": front_res.hip.y,
                    "cm_per_px": (
                        round(front_res.cm_per_px, 6)
                        if front_res.cm_per_px is not None
                        else None
                    ),
                },
                "side": {
                    "image_size_wh": [side_res.image_width, side_res.image_height],
                    "H_px": round(side_res.height_px, 2),
                    "W_shoulder_px": round(side_res.shoulder.width_px, 2),
                    "W_side_px": round(side_res.waist.width_px, 2),
                    "W_hip_px": round(side_res.hip.width_px, 2),
                    "y_shoulder": side_res.shoulder.y,
                    "y_waist": side_res.waist.y,
                    "y_hip": side_res.hip.y,
                    "cm_per_px": (
                        round(side_res.cm_per_px, 6)
                        if side_res.cm_per_px is not None
                        else None
                    ),
                },
            },
            "debug_files": debug_files,
        }

    except VisionPipelineError as exc:
        if raise_on_error:
            raise
        return {
            "status": "error",
            "mode": "standing_straight",
            "error": {"code": exc.code, "message": exc.message},
            "warnings": [],
            "features": None,
            "quality_checks": None,
            "raw_measurements": None,
            "debug_files": None,
        }
    except Exception as exc:
        if raise_on_error:
            raise
        return {
            "status": "error",
            "mode": "standing_straight",
            "error": {"code": "UNEXPECTED_ERROR", "message": f"เกิดข้อผิดพลาดที่ไม่คาดคิด: {exc}"},
            "warnings": [],
            "features": None,
            "quality_checks": None,
            "raw_measurements": None,
            "debug_files": None,
        }


# ===========================================================================
# 👇 แก้ที่อยู่รูปตรงนี้แล้วกด Run ได้เลย (สำหรับโหมดยืนตรงแขนแนบลำตัว) 👇
# ===========================================================================
DEFAULT_FRONT_IMAGE = "Front-Side/D003-1.jpg"
DEFAULT_SIDE_IMAGE = "Front-Side/D003-2.jpg"
DEFAULT_HEIGHT_CM: Optional[float] = None  # ใส่ None ถ้าไม่ระบุ หรือใส่ตัวเลข ซม. เช่น 170.0
DEFAULT_USE_DEPTH_V2 = False
DEFAULT_DEBUG_DIR = "debug_outputs_standing"
# ===========================================================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EvalFat AI — Standing Straight (Arms-Down) Posture Pipeline"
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

    output = extract_body_features_standing(
        front_image_path=args.front,
        side_image_path=args.side,
        user_height_cm=args.height,
        use_depth_v2=args.use_depth_v2,
        debug_output_dir=args.debug_dir,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
