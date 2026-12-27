"""
EvalFat AI — Vision-Only Biometric Feature Extraction Pipeline
==============================================================

สกัดฟีเจอร์สัดส่วนร่างกายจากภาพถ่าย 2 มุม (หน้าตรงและด้านข้าง) โดยใช้
MediaPipe Pose + Segmentation และรองรับการประมาณความลึกเสริมด้วย
Depth Anything V2 (Hugging Face Transformers)

Required Packages (pip install):
--------------------------------
# Core dependencies (บังคับ)
pip install numpy opencv-python pillow mediapipe

# Optional dependencies (เฉพาะเมื่อเปิดใช้งาน use_depth_v2=True)
pip install torch transformers

Example CLI Usage:
------------------
python vision_pipeline.py \
    --front path/to/front.jpg \
    --side path/to/side.jpg \
    --height 172.5 \
    --debug-dir ./debug_outputs
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MIN_DETECTION_CONFIDENCE: float = 0.65
DEFAULT_SEGMENTATION_THRESHOLD: float = 0.5
DEFAULT_BLUR_THRESHOLD: float = 40.0  # Variance of Laplacian (lower = blurrier)
DEFAULT_VISIBILITY_THRESHOLD: float = 0.5
WAIST_RATIO_FROM_SHOULDER: float = 0.65
DEPTH_V2_MODEL_ID: str = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_WAIST_BAND_HALF_PX: int = 10

# MediaPipe Pose Landmark indices
LM_MOUTH_LEFT = 9
LM_MOUTH_RIGHT = 10
LM_LEFT_SHOULDER = 11
LM_RIGHT_SHOULDER = 12
LM_LEFT_ELBOW = 13
LM_RIGHT_ELBOW = 14
LM_LEFT_WRIST = 15
LM_RIGHT_WRIST = 16
LM_LEFT_HIP = 23
LM_RIGHT_HIP = 24
LM_LEFT_KNEE = 25
LM_RIGHT_KNEE = 26

# Lazy cache for Depth Anything V2 model/processor
_DEPTH_MODEL_CACHE: Dict[str, Tuple[Any, Any, str]] = {}


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------
class VisionPipelineError(Exception):
    """Base exception for EvalFat AI vision pipeline errors."""

    def __init__(self, message: str, code: str = "PIPELINE_ERROR") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ImageLoadError(VisionPipelineError):
    """Raised when an input image cannot be found, opened, or decoded."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="IMAGE_LOAD_ERROR")


class ImageQualityError(VisionPipelineError):
    """Raised when an input image is too blurry or invalid for measurement."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="IMAGE_QUALITY_ERROR")


class PoseNotDetectedError(VisionPipelineError):
    """Raised when MediaPipe fails to detect a human body or key landmarks."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="POSE_NOT_DETECTED")


class SegmentationError(VisionPipelineError):
    """Raised when the segmentation mask is missing or cannot be measured."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="SEGMENTATION_ERROR")


class DepthEstimationError(VisionPipelineError):
    """Raised when Depth Anything V2 fails to load or run inference."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="DEPTH_ESTIMATION_ERROR")


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class HorizontalSpan:
    """Silhouette measurement along a horizontal slice of the binary mask."""

    y: int
    x_left: int
    x_right: int
    width_px: float
    width_ratio: float
    width_cm: Optional[float]


@dataclass
class ViewAnalysis:
    """Complete MediaPipe pose + silhouette measurement result for one view."""

    view_name: str
    image_width: int
    image_height: int
    binary_mask: np.ndarray
    y_top: int
    y_bottom: int
    height_px: float
    cm_per_px: Optional[float]
    shoulder: HorizontalSpan
    waist: HorizontalSpan
    hip: HorizontalSpan
    hands_on_head_passed: bool
    hands_on_head_detail: str
    blur_score: float
    is_blurry: bool
    key_landmarks_px: Dict[str, Tuple[int, int, float]]
    all_landmarks_px: List[Tuple[int, int, float]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Input & Preprocessing
# ---------------------------------------------------------------------------
def load_image_with_exif(image_path: Union[str, Path]) -> np.ndarray:
    """Load an image from disk, auto-correct EXIF orientation, and return RGB array.

    Args:
        image_path: Path to the image file.

    Returns:
        RGB image as uint8 NumPy array with shape (H, W, 3).

    Raises:
        ImageLoadError: If file does not exist or cannot be decoded.
    """
    path = Path(image_path)
    if not path.is_file():
        raise ImageLoadError(f"ไม่พบไฟล์ภาพ: {path}")

    try:
        with Image.open(path) as img:
            # แก้ไขการหมุนภาพอัตโนมัติตาม EXIF Orientation (ป้องกันภาพจากมือถือเอียง)
            img_oriented = ImageOps.exif_transpose(img)
            img_rgb = img_oriented.convert("RGB")
            array = np.asarray(img_rgb, dtype=np.uint8)
    except Exception as exc:
        raise ImageLoadError(f"ไม่สามารถเปิดหรืออ่านไฟล์ภาพ '{path}' ได้: {exc}") from exc

    if array.ndim != 3 or array.shape[2] != 3 or array.shape[0] < 64 or array.shape[1] < 64:
        raise ImageLoadError(
            f"ขนาดหรือรูปแบบของภาพ '{path}' ไม่ถูกต้อง: shape={array.shape}"
        )

    # ตัดขอบดำสนิท (Letterbox bars จากภาพแคปหน้าจอมือถือ) อัตโนมัติ เพื่อไม่ให้ MediaPipe สับสน
    non_black_rows = np.where(array.max(axis=(1, 2)) > 10)[0]
    non_black_cols = np.where(array.max(axis=(0, 2)) > 10)[0]
    if non_black_rows.size >= 64 and non_black_cols.size >= 64:
        r0, r1 = int(non_black_rows[0]), int(non_black_rows[-1]) + 1
        c0, c1 = int(non_black_cols[0]), int(non_black_cols[-1]) + 1
        if (r0 > 0 or r1 < array.shape[0] or c0 > 0 or c1 < array.shape[1]):
            array = np.ascontiguousarray(array[r0:r1, c0:c1])

    return array


def assess_image_sharpness(
    image_rgb: np.ndarray,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
) -> Tuple[float, bool]:
    """Estimate image sharpness using the Variance of Laplacian method.

    Args:
        image_rgb: Input RGB image.
        blur_threshold: Minimum variance considered sharp.

    Returns:
        Tuple of (blur_score, is_blurry).
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    # Resize large images to a consistent width for scale-invariant blur scoring
    h, w = gray.shape
    if w > 800:
        scale = 800.0 / w
        gray = cv2.resize(gray, (800, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return score, score < blur_threshold


# ---------------------------------------------------------------------------
# 2. Pose & Body Segmentation (MediaPipe)
# ---------------------------------------------------------------------------
def clean_segmentation_mask(
    raw_mask: Optional[np.ndarray],
    threshold: float = DEFAULT_SEGMENTATION_THRESHOLD,
) -> np.ndarray:
    """Convert MediaPipe probability mask to a clean binary mask (largest component).

    Args:
        raw_mask: Float segmentation mask from MediaPipe with values in [0, 1].
        threshold: Foreground probability cutoff.

    Returns:
        Binary uint8 mask with values in {0, 1}.

    Raises:
        SegmentationError: If mask is missing or contains no foreground pixels.
    """
    if raw_mask is None:
        raise SegmentationError("ไม่พบ segmentation_mask จาก MediaPipe")

    binary = (raw_mask >= threshold).astype(np.uint8)
    if int(binary.sum()) == 0:
        raise SegmentationError("segmentation_mask ว่างเปล่า (ไม่พบพื้นที่ตัวบุคคล)")

    # เก็บเฉพาะ Connected Component ที่มีพื้นที่ใหญ่ที่สุด เพื่อลดจุดรบกวนจากพื้นหลัง
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        raise SegmentationError("ไม่สามารถแยกโครงร่างตัวบุคคลออกจากพื้นหลังได้")

    # label 0 คือ background; หา label ที่มี area สูงสุดใน foreground (1..num_labels-1)
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cleaned = (labels == largest_label).astype(np.uint8)
    return cleaned


def _get_landmark_y(
    landmarks: Any,
    indices: Tuple[int, int],
    image_height: int,
    visibility_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
) -> int:
    """Compute pixel Y coordinate from a pair of symmetric landmarks (left, right)."""
    ys: List[float] = []
    weights: List[float] = []

    for idx in indices:
        lm = landmarks[idx]
        vis = float(getattr(lm, "visibility", 1.0))
        if vis >= visibility_threshold:
            ys.append(float(lm.y) * image_height)
            weights.append(vis)

    # Fallback: หาก visibility ต่ำทั้งคู่ ให้ใช้ค่าเฉลี่ยของทั้งสองจุด
    if not ys:
        ys = [float(landmarks[idx].y) * image_height for idx in indices]
        y_val = float(np.mean(ys))
    else:
        y_val = float(np.average(ys, weights=weights))

    return int(np.clip(round(y_val), 0, image_height - 1))


def check_hands_on_head(
    landmarks: Any,
    view_name: str,
    visibility_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
) -> Tuple[bool, str]:
    """Verify that wrists (15, 16) are positioned higher than shoulders (11, 12).

    Note: In image coordinates, Y increases downward, so "higher" means smaller Y.

    Args:
        landmarks: MediaPipe pose_landmarks.landmark list.
        view_name: "front" or "side".
        visibility_threshold: Minimum landmark visibility to enforce in side view.

    Returns:
        Tuple of (passed, detail_message).
    """
    l_sh, r_sh = landmarks[LM_LEFT_SHOULDER], landmarks[LM_RIGHT_SHOULDER]
    l_wr, r_wr = landmarks[LM_LEFT_WRIST], landmarks[LM_RIGHT_WRIST]

    if view_name == "front":
        left_ok = l_wr.y < l_sh.y
        right_ok = r_wr.y < r_sh.y
        passed = bool(left_ok and right_ok)
        if passed:
            return True, "ข้อมือทั้งสองข้างอยู่สูงกว่าระดับไหล่ (ผ่าน)"
        missing = []
        if not left_ok:
            missing.append("ข้อมือซ้าย")
        if not right_ok:
            missing.append("ข้อมือขวา")
        return False, f"ตรวจพบ {'และ'.join(missing)} อยู่ต่ำกว่าระดับไหล่ในภาพหน้าตรง"

    # สำหรับภาพด้านข้าง แขนอีกข้างอาจถูกบัง จึงตรวจสอบเฉพาะข้างที่มองเห็นชัดเจน
    checks: List[Tuple[str, bool]] = []
    if l_wr.visibility >= visibility_threshold and l_sh.visibility >= visibility_threshold:
        checks.append(("ข้อมือซ้าย", l_wr.y < l_sh.y))
    if r_wr.visibility >= visibility_threshold and r_sh.visibility >= visibility_threshold:
        checks.append(("ข้อมือขวา", r_wr.y < r_sh.y))

    if not checks:
        # Fallback: เทียบค่าเฉลี่ยข้อมือกับค่าเฉลี่ยไหล่
        avg_wr_y = 0.5 * (l_wr.y + r_wr.y)
        avg_sh_y = 0.5 * (l_sh.y + r_sh.y)
        passed = bool(avg_wr_y < avg_sh_y)
        detail = (
            "ข้อมืออยู่สูงกว่าระดับไหล่ในภาพด้านข้าง (ผ่าน)"
            if passed
            else "ข้อมืออยู่ต่ำกว่าระดับไหล่ในภาพด้านข้าง"
        )
        return passed, detail

    passed = all(ok for _, ok in checks)
    if passed:
        return True, "ข้อมือฝั่งที่มองเห็นอยู่สูงกว่าระดับไหล่ในภาพด้านข้าง (ผ่าน)"
    failed_sides = [name for name, ok in checks if not ok]
    return False, f"ตรวจพบ {'และ'.join(failed_sides)} อยู่ต่ำกว่าระดับไหล่ในภาพด้านข้าง"


def extract_silhouette_span(
    binary_mask: np.ndarray,
    y_coord: int,
    height_px: float,
    cm_per_px: Optional[float] = None,
    band_half_height: int = 2,
) -> HorizontalSpan:
    """Measure leftmost-to-rightmost foreground pixel width of the mask at y_coord.

    Uses a small vertical band (y ± band_half_height) and takes the median span to
    stay robust against 1-pixel mask boundary jitter.

    Args:
        binary_mask: Clean binary mask of shape (H, W) with values in {0, 1}.
        y_coord: Target Y row index in pixels.
        height_px: Person silhouette height in pixels (for scale-invariant ratio).
        cm_per_px: Optional calibration factor (cm per pixel) when height is provided.
        band_half_height: Half-height of smoothing band in pixels.

    Returns:
        HorizontalSpan containing pixel bounds, width in px, height-normalized ratio, and optional cm.

    Raises:
        SegmentationError: If no foreground pixels exist at the target level.
    """
    h, _ = binary_mask.shape
    y_min = max(0, y_coord - band_half_height)
    y_max = min(h - 1, y_coord + band_half_height)

    x_lefts: List[int] = []
    x_rights: List[int] = []
    widths: List[float] = []

    for row_idx in range(y_min, y_max + 1):
        xs = np.flatnonzero(binary_mask[row_idx] > 0)
        if xs.size > 0:
            xl = int(xs[0])
            xr = int(xs[-1])
            x_lefts.append(xl)
            x_rights.append(xr)
            widths.append(float(xr - xl + 1))

    if not widths:
        raise SegmentationError(
            f"ไม่พบพิกเซลของตัวบุคคลใน segmentation_mask ที่ระดับความสูง y={y_coord}"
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


# MediaPipe Tasks model URLs (fallback when mp.solutions is unavailable in mediapipe >= 0.10.21 / 1.x)
_POSE_TASK_MODEL_URLS: Dict[int, Tuple[str, str]] = {
    0: (
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    ),
    1: (
        "pose_landmarker_full.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    ),
    2: (
        "pose_landmarker_heavy.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    ),
}


def _ensure_pose_task_model(model_complexity: int = 2) -> Path:
    """Download and cache the official MediaPipe PoseLandmarker .task model if needed."""
    filename, url = _POSE_TASK_MODEL_URLS.get(model_complexity, _POSE_TASK_MODEL_URLS[2])
    model_dir = Path(__file__).resolve().parent.parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / filename
    if not model_path.is_file():
        urllib.request.urlretrieve(url, str(model_path))
    return model_path


class _UnifiedPoseDetector:
    """Wrapper supporting both legacy `mp.solutions.pose` and MediaPipe Tasks `PoseLandmarker`."""

    def __init__(
        self,
        model_complexity: int = 2,
        min_detection_confidence: float = DEFAULT_MIN_DETECTION_CONFIDENCE,
    ) -> None:
        self._model_complexity = model_complexity
        self._min_detection_confidence = min_detection_confidence
        self._use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
        self._detector: Any = None

    def __enter__(self) -> "_UnifiedPoseDetector":
        if self._use_solutions:
            self._detector = mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=self._model_complexity,
                enable_segmentation=True,
                min_detection_confidence=self._min_detection_confidence,
            )
            self._detector.__enter__()
        else:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision as mp_vision

            model_path = _ensure_pose_task_model(self._model_complexity)
            options = mp_vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=self._min_detection_confidence,
                output_segmentation_masks=True,
            )
            self._detector = mp_vision.PoseLandmarker.create_from_options(options)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._detector is not None:
            if self._use_solutions:
                self._detector.__exit__(exc_type, exc_val, exc_tb)
            else:
                self._detector.close()
            self._detector = None

    def detect(self, image_rgb: np.ndarray) -> Tuple[Optional[Any], Optional[np.ndarray]]:
        """Return (landmarks_list, raw_segmentation_mask_2d) for an RGB image."""
        if self._use_solutions:
            res = self._detector.process(image_rgb)
            if res.pose_landmarks is None:
                return None, None
            return res.pose_landmarks.landmark, res.segmentation_mask

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(image_rgb),
        )
        res = self._detector.detect(mp_image)
        if not res.pose_landmarks:
            return None, None
        landmarks = res.pose_landmarks[0]
        raw_mask: Optional[np.ndarray] = None
        if res.segmentation_masks:
            raw_mask = np.squeeze(res.segmentation_masks[0].numpy_view()).astype(np.float32)
        return landmarks, raw_mask


def analyze_single_view(
    image_rgb: np.ndarray,
    user_height_cm: Optional[float],
    view_name: str,
    pose_detector: Any,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    segmentation_threshold: float = DEFAULT_SEGMENTATION_THRESHOLD,
    reject_blurry: bool = False,
) -> ViewAnalysis:
    """Run MediaPipe Pose + Segmentation and extract silhouette measurements for one view.

    Args:
        image_rgb: EXIF-corrected RGB image array.
        user_height_cm: Ground-truth user height in centimeters.
        view_name: Identifier for the view ("front" or "side").
        pose_detector: Initialized `mediapipe.solutions.pose.Pose` instance.
        blur_threshold: Laplacian variance threshold for blur detection.
        segmentation_threshold: Foreground cutoff for MediaPipe segmentation mask.
        reject_blurry: If True, raises ImageQualityError when image is blurry.

    Returns:
        ViewAnalysis object containing all pixel & calibrated measurements.
    """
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

    binary_mask = clean_segmentation_mask(
        raw_mask,
        threshold=segmentation_threshold,
    )

    # ความสูงตัวคนจริงในภาพ (H_px) จากขอบบนสุดถึงล่างสุดของ Mask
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

    # อัตราส่วนแปลงพิกเซลเป็นเซนติเมตร (หากระบุส่วนสูง): W_real_cm = (user_height_cm * W_px) / H_px
    cm_per_px: Optional[float] = (
        (user_height_cm / height_px) if user_height_cm is not None else None
    )

    # Landmark-guided Y levels: ไหล่, สะโพก, และเอว (65% จากไหล่ลงมาหาสะโพก)
    y_shoulder = _get_landmark_y(landmarks, (LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER), img_h)
    y_hip = _get_landmark_y(landmarks, (LM_LEFT_HIP, LM_RIGHT_HIP), img_h)
    if y_hip <= y_shoulder:
        raise PoseNotDetectedError(
            f"ตำแหน่งไหล่ (y={y_shoulder}) และสะโพก (y={y_hip}) ในภาพมุม {view_name} ผิดปกติ"
        )

    y_waist = int(round(y_shoulder + WAIST_RATIO_FROM_SHOULDER * (y_hip - y_shoulder)))
    y_waist = int(np.clip(y_waist, 0, img_h - 1))

    # วัดความกว้างจริงจากขอบซ้ายสุดถึงขวาสุดของ segmentation_mask
    shoulder_span = extract_silhouette_span(binary_mask, y_shoulder, height_px, cm_per_px)
    waist_span = extract_silhouette_span(binary_mask, y_waist, height_px, cm_per_px)
    hip_span = extract_silhouette_span(binary_mask, y_hip, height_px, cm_per_px)

    # Hands on Head Check
    hands_ok, hands_detail = check_hands_on_head(landmarks, view_name=view_name)

    # เก็บพิกัด Landmark สำคัญสำหรับ Debug Overlay
    key_indices = {
        "left_shoulder": LM_LEFT_SHOULDER,
        "right_shoulder": LM_RIGHT_SHOULDER,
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
        hands_on_head_passed=hands_ok,
        hands_on_head_detail=hands_detail,
        blur_score=blur_score,
        is_blurry=is_blurry,
        key_landmarks_px=key_landmarks_px,
        all_landmarks_px=all_landmarks_px,
    )


# ---------------------------------------------------------------------------
# 3. Scale Calibration & Biometric Formulas
# ---------------------------------------------------------------------------
def pixels_to_cm(width_px: float, height_px: float, user_height_cm: float) -> float:
    """Convert pixel width to real-world centimeters using user height calibration.

    Formula: W_real_cm = (user_height_cm * W_px) / H_px
    """
    if height_px <= 0:
        raise ValueError("height_px must be positive.")
    return (user_height_cm * width_px) / height_px


def compute_elliptical_area(w_front_cm: float, w_side_cm: float) -> Tuple[float, float]:
    """Compute Elliptical Cylinder Cross-Sectional Area in cm² and m².

    Formula: Area = (pi / 4) * W_front_cm * W_side_cm

    Returns:
        Tuple of (area_cm2, area_m2).
    """
    area_cm2 = (math.pi / 4.0) * w_front_cm * w_side_cm
    area_m2 = area_cm2 / 10_000.0
    return area_cm2, area_m2


def compute_v_taper_ratio(w_shoulder_px: float, w_hip_px: float) -> float:
    """Compute V-Taper Ratio = W_shoulder_px / W_hip_px from the front image."""
    if w_hip_px <= 0:
        raise SegmentationError("ไม่สามารถคำนวณ V-Taper Ratio ได้เนื่องจาก W_hip_px เป็น 0")
    return w_shoulder_px / w_hip_px


def ellipse_circumference_ramanujan(d1_cm: float, d2_cm: float) -> float:
    """Estimate circumference (cm) of an elliptical cross-section from front & side diameters.

    Uses Ramanujan's second approximation:
        C ≈ pi * [3(a + b) - sqrt((3a + b)(a + 3b))], where a = d1/2, b = d2/2.
    """
    a = max(0.0, d1_cm / 2.0)
    b = max(0.0, d2_cm / 2.0)
    if a == 0.0 and b == 0.0:
        return 0.0
    return math.pi * (3.0 * (a + b) - math.sqrt(max(0.0, (3.0 * a + b) * (a + 3.0 * b))))


def _contiguous_runs_1d(row_mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive (start_x, end_x) tuples for all contiguous foreground runs."""
    xs = np.flatnonzero(row_mask > 0)
    if xs.size == 0:
        return []
    breaks = np.where(np.diff(xs) > 1)[0]
    starts = np.r_[xs[0], xs[breaks + 1]]
    ends = np.r_[xs[breaks], xs[-1]]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _measure_local_run_px(
    binary_mask: np.ndarray,
    x_target: int,
    y_target: int,
    band_half_height: int = 2,
    use_outer_radius_if_wider_than: Optional[float] = None,
    torso_center_x: Optional[int] = None,
) -> Optional[float]:
    """Measure width (px) of the foreground run containing x_target at y_target.

    If `use_outer_radius_if_wider_than` is set and the run is wider than that threshold
    (e.g., upper arm merged with torso), falls back to `2 * |x_outer - x_target|`.
    """
    h, _ = binary_mask.shape
    y_min = max(0, y_target - band_half_height)
    y_max = min(h - 1, y_target + band_half_height)
    widths: List[float] = []

    for row_idx in range(y_min, y_max + 1):
        runs = _contiguous_runs_1d(binary_mask[row_idx])
        if not runs:
            continue
        chosen = None
        for s, e in runs:
            if s <= x_target <= e:
                chosen = (s, e)
                break
        if chosen is None:
            chosen = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - x_target))

        xl, xr = chosen
        w_run = float(xr - xl + 1)

        if (
            use_outer_radius_if_wider_than is not None
            and torso_center_x is not None
            and w_run > use_outer_radius_if_wider_than
        ):
            # Limb merged with torso: mirror distance from limb centerline to outer edge
            if x_target < torso_center_x:
                w_est = 2.0 * max(1.0, float(x_target - xl))
            else:
                w_est = 2.0 * max(1.0, float(xr - x_target))
            widths.append(min(w_est, use_outer_radius_if_wider_than))
        else:
            widths.append(w_run)

    return float(np.median(widths)) if widths else None


def compute_anthropometric_ml_table(
    front_res: ViewAnalysis,
    side_res: ViewAnalysis,
    user_height_cm: Optional[float] = None,
    user_weight_kg: Optional[float] = None,
    user_age: Optional[int] = None,
) -> Dict[str, Optional[float]]:
    """Estimate the 12-column anthropometric ML feature table from 2-view analyses.

    Columns (matching BodyFat dataset units):
        - Age        : years (user input)
        - Chest      : chest circumference (cm)
        - Abdomen    : waist/abdomen circumference (cm)
        - Hip        : hip circumference (cm)
        - Thigh      : thigh circumference (cm)
        - Biceps     : upper-arm circumference (cm)
        - Forearm    : forearm circumference (cm)
        - Wrist      : wrist circumference (cm)
        - BMI        : weight_kg / (height_m ** 2)
        - WHtR       : Abdomen / Height_cm
        - Navy_BF    : 86.010 * log10(Abdomen - Neck) - 70.041 * log10(Height_cm) + 36.76
        - Lean_Index : (Neck + Forearm + Wrist) / Abdomen
    """
    f_pts = front_res.all_landmarks_px
    s_pts = side_res.all_landmarks_px

    # Helper to convert pixel width in front/side view to cm (or None if height omitted)
    def _f_cm(w_px: Optional[float]) -> Optional[float]:
        if w_px is None or user_height_cm is None:
            return None
        return pixels_to_cm(w_px, front_res.height_px, user_height_cm)

    def _s_cm(w_px: Optional[float]) -> Optional[float]:
        if w_px is None or user_height_cm is None:
            return None
        return pixels_to_cm(w_px, side_res.height_px, user_height_cm)

    # 1. Abdomen & Hip circumferences (from already-measured front & side spans)
    abdomen_cm: Optional[float] = None
    hip_cm: Optional[float] = None
    whtr: Optional[float] = None

    # WHtR can even be estimated without height using normalized ratios!
    abdomen_ratio = ellipse_circumference_ramanujan(
        front_res.waist.width_ratio, side_res.waist.width_ratio
    )
    whtr = abdomen_ratio

    if user_height_cm is not None:
        abdomen_cm = ellipse_circumference_ramanujan(
            _f_cm(front_res.waist.width_px) or 0.0,
            _s_cm(side_res.waist.width_px) or 0.0,
        )
        hip_cm = ellipse_circumference_ramanujan(
            _f_cm(front_res.hip.width_px) or 0.0,
            _s_cm(side_res.hip.width_px) or 0.0,
        )
        whtr = abdomen_cm / user_height_cm

    # 2. Chest circumference (25% down from shoulder to hip)
    chest_cm: Optional[float] = None
    if len(f_pts) > LM_RIGHT_KNEE and len(s_pts) > LM_RIGHT_KNEE and user_height_cm is not None:
        f_sh_cx = int(round(0.5 * (f_pts[LM_LEFT_SHOULDER][0] + f_pts[LM_RIGHT_SHOULDER][0])))
        f_hip_cx = int(round(0.5 * (f_pts[LM_LEFT_HIP][0] + f_pts[LM_RIGHT_HIP][0])))
        f_y_chest = int(round(front_res.shoulder.y + 0.25 * (front_res.hip.y - front_res.shoulder.y)))
        s_y_chest = int(round(side_res.shoulder.y + 0.25 * (side_res.hip.y - side_res.shoulder.y)))
        f_cx_chest = int(round(f_sh_cx + 0.25 * (f_hip_cx - f_sh_cx)))

        # Front chest width (clamped to shoulder width so sleeves/arms don't inflate chest)
        w_chest_f_px = _measure_local_run_px(front_res.binary_mask, f_cx_chest, f_y_chest)
        if w_chest_f_px is not None:
            w_chest_f_px = min(w_chest_f_px, front_res.shoulder.width_px)
        try:
            s_chest_span = extract_silhouette_span(
                side_res.binary_mask, s_y_chest, side_res.height_px, side_res.cm_per_px
            )
            w_chest_s_px: Optional[float] = s_chest_span.width_px
        except SegmentationError:
            w_chest_s_px = side_res.waist.width_px

        if w_chest_f_px is not None and w_chest_s_px is not None:
            chest_cm = ellipse_circumference_ramanujan(
                _f_cm(w_chest_f_px) or 0.0,
                _s_cm(w_chest_s_px) or 0.0,
            )

    # 3. Neck circumference (narrowest horizontal slice between mouth and shoulder)
    neck_cm: Optional[float] = None
    if len(f_pts) > LM_RIGHT_SHOULDER and len(s_pts) > LM_RIGHT_SHOULDER and user_height_cm is not None:
        f_y_mouth = 0.5 * (f_pts[LM_MOUTH_LEFT][1] + f_pts[LM_MOUTH_RIGHT][1])
        f_x_neck = int(round(0.5 * (f_pts[LM_LEFT_SHOULDER][0] + f_pts[LM_RIGHT_SHOULDER][0])))
        f_neck_candidates: List[float] = []
        for frac in (0.30, 0.40, 0.50, 0.60):
            yn = int(np.clip(round(f_y_mouth + frac * (front_res.shoulder.y - f_y_mouth)), 0, front_res.image_height - 1))
            wn = _measure_local_run_px(front_res.binary_mask, f_x_neck, yn, band_half_height=1)
            if wn is not None:
                f_neck_candidates.append(wn)
        w_neck_f_px = min(f_neck_candidates) if f_neck_candidates else None

        s_y_mouth = 0.5 * (s_pts[LM_MOUTH_LEFT][1] + s_pts[LM_MOUTH_RIGHT][1])
        s_neck_candidates: List[float] = []
        for frac in (0.30, 0.40, 0.50, 0.60):
            yn = int(np.clip(round(s_y_mouth + frac * (side_res.shoulder.y - s_y_mouth)), 0, side_res.image_height - 1))
            try:
                wn_s = extract_silhouette_span(
                    side_res.binary_mask, yn, side_res.height_px, side_res.cm_per_px, band_half_height=1
                ).width_px
                s_neck_candidates.append(wn_s)
            except SegmentationError:
                pass
        w_neck_s_px = min(s_neck_candidates) if s_neck_candidates else w_neck_f_px

        if w_neck_f_px is not None and w_neck_s_px is not None:
            neck_cm = ellipse_circumference_ramanujan(
                _f_cm(w_neck_f_px) or 0.0,
                _s_cm(w_neck_s_px) or 0.0,
            )

    # 4. Thigh circumference (30% from hip down to knee)
    thigh_cm: Optional[float] = None
    if len(f_pts) > LM_RIGHT_KNEE and len(s_pts) > LM_RIGHT_KNEE and user_height_cm is not None:
        f_thigh_ws: List[float] = []
        for h_idx, k_idx in ((LM_LEFT_HIP, LM_LEFT_KNEE), (LM_RIGHT_HIP, LM_RIGHT_KNEE)):
            hx, hy, hv = f_pts[h_idx]
            kx, ky, kv = f_pts[k_idx]
            if hv >= 0.4 and kv >= 0.4 and ky > hy:
                tx = int(round(hx + 0.30 * (kx - hx)))
                ty = int(round(hy + 0.30 * (ky - hy)))
                tw = _measure_local_run_px(front_res.binary_mask, tx, ty)
                # If both thighs touch (run spans across both legs), split in half
                if tw is not None and tw > 0.16 * front_res.height_px:
                    tw = tw * 0.5
                if tw is not None:
                    f_thigh_ws.append(tw)

        s_hy = 0.5 * (s_pts[LM_LEFT_HIP][1] + s_pts[LM_RIGHT_HIP][1])
        s_ky = 0.5 * (s_pts[LM_LEFT_KNEE][1] + s_pts[LM_RIGHT_KNEE][1])
        s_ty = int(np.clip(round(s_hy + 0.30 * (s_ky - s_hy)), 0, side_res.image_height - 1))
        try:
            w_thigh_s_px: Optional[float] = extract_silhouette_span(
                side_res.binary_mask, s_ty, side_res.height_px, side_res.cm_per_px
            ).width_px
        except SegmentationError:
            w_thigh_s_px = None

        if f_thigh_ws:
            w_thigh_f_cm = _f_cm(float(np.mean(f_thigh_ws))) or 0.0
            w_thigh_s_cm = _s_cm(w_thigh_s_px) if w_thigh_s_px is not None else w_thigh_f_cm
            thigh_cm = ellipse_circumference_ramanujan(w_thigh_f_cm, w_thigh_s_cm or w_thigh_f_cm)

    # 5. Biceps, Forearm, Wrist circumferences (circular cross-section C = pi * d)
    biceps_cm: Optional[float] = None
    forearm_cm: Optional[float] = None
    wrist_cm: Optional[float] = None

    if len(f_pts) > LM_RIGHT_HIP and user_height_cm is not None:
        torso_cx = int(round(0.5 * (f_pts[LM_LEFT_HIP][0] + f_pts[LM_RIGHT_HIP][0])))

        biceps_ws: List[float] = []
        forearm_ws: List[float] = []
        wrist_ws: List[float] = []

        for sh_i, el_i, wr_i in (
            (LM_LEFT_SHOULDER, LM_LEFT_ELBOW, LM_LEFT_WRIST),
            (LM_RIGHT_SHOULDER, LM_RIGHT_ELBOW, LM_RIGHT_WRIST),
        ):
            sx, sy, sv = f_pts[sh_i]
            ex, ey, ev = f_pts[el_i]
            wx, wy, wv = f_pts[wr_i]

            if sv >= 0.4 and ev >= 0.4:
                bx = int(round(sx + 0.70 * (ex - sx)))
                by = int(round(sy + 0.70 * (ey - sy)))
                bw = _measure_local_run_px(
                    front_res.binary_mask,
                    bx,
                    by,
                    use_outer_radius_if_wider_than=0.075 * front_res.height_px,
                    torso_center_x=torso_cx,
                )
                if bw is not None:
                    biceps_ws.append(bw)

            if ev >= 0.4 and wv >= 0.4:
                fx = int(round(ex + 0.35 * (wx - ex)))
                fy = int(round(ey + 0.35 * (wy - ey)))
                fw = _measure_local_run_px(
                    front_res.binary_mask,
                    fx,
                    fy,
                    use_outer_radius_if_wider_than=0.08 * front_res.height_px,
                    torso_center_x=torso_cx,
                )
                if fw is not None:
                    forearm_ws.append(fw)

            if wv >= 0.4:
                ww = _measure_local_run_px(
                    front_res.binary_mask,
                    wx,
                    wy,
                    use_outer_radius_if_wider_than=0.06 * front_res.height_px,
                    torso_center_x=torso_cx,
                )
                if ww is not None:
                    wrist_ws.append(ww)

        if biceps_ws:
            biceps_cm = math.pi * (_f_cm(float(np.mean(biceps_ws))) or 0.0)
        if forearm_ws:
            forearm_cm = math.pi * (_f_cm(float(np.mean(forearm_ws))) or 0.0)
        if wrist_ws:
            wrist_cm = math.pi * (_f_cm(float(np.mean(wrist_ws))) or 0.0)

    # 6. Derived Indexes: BMI, Navy_BF, Lean_Index
    bmi: Optional[float] = None
    if user_weight_kg is not None and user_height_cm is not None and user_height_cm > 0:
        bmi = float(user_weight_kg) / ((user_height_cm / 100.0) ** 2)

    navy_bf: Optional[float] = None
    if abdomen_cm is not None and neck_cm is not None and user_height_cm is not None:
        diff = abdomen_cm - neck_cm
        if diff > 1.0:
            navy_bf = 86.010 * math.log10(diff) - 70.041 * math.log10(user_height_cm) + 36.76

    lean_index: Optional[float] = None
    if (
        neck_cm is not None
        and forearm_cm is not None
        and wrist_cm is not None
        and abdomen_cm is not None
        and abdomen_cm > 0
    ):
        lean_index = (neck_cm + forearm_cm + wrist_cm) / abdomen_cm

    def _r(val: Optional[float], ndigits: int = 2) -> Optional[float]:
        return round(val, ndigits) if val is not None else None

    return {
        "Age": int(user_age) if user_age is not None else None,
        "Chest": _r(chest_cm, 2),
        "Abdomen": _r(abdomen_cm, 2),
        "Hip": _r(hip_cm, 2),
        "Thigh": _r(thigh_cm, 2),
        "Biceps": _r(biceps_cm, 2),
        "Forearm": _r(forearm_cm, 2),
        "Wrist": _r(wrist_cm, 2),
        "BMI": _r(bmi, 2),
        "WHtR": _r(whtr, 4),
        "Navy_BF": _r(navy_bf, 2),
        "Lean_Index": _r(lean_index, 4),
        "_Neck_cm": _r(neck_cm, 2),  # ใช้ประกอบการคำนวณ Navy_BF และ Lean_Index
    }


# ---------------------------------------------------------------------------
# 4. Optional Depth Estimation (Depth Anything V2)
# ---------------------------------------------------------------------------
def _load_depth_v2_model(model_id: str = DEPTH_V2_MODEL_ID) -> Tuple[Any, Any, str]:
    """Lazily load and cache Depth Anything V2 processor and model."""
    if model_id in _DEPTH_MODEL_CACHE:
        return _DEPTH_MODEL_CACHE[model_id]

    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as exc:
        raise DepthEstimationError(
            "ต้องติดตั้ง 'torch' และ 'transformers' ก่อนใช้งาน use_depth_v2=True "
            "(pip install torch transformers)"
        ) from exc

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    try:
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForDepthEstimation.from_pretrained(model_id)
        model.to(device)
        model.eval()
    except Exception as exc:
        raise DepthEstimationError(
            f"ไม่สามารถโหลดโมเดล '{model_id}' ได้: {exc}"
        ) from exc

    _DEPTH_MODEL_CACHE[model_id] = (processor, model, device)
    return processor, model, device


def estimate_abdominal_depth_v2_with_map(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    y_waist: int,
    band_half_px: int = DEPTH_WAIST_BAND_HALF_PX,
    model_id: str = DEPTH_V2_MODEL_ID,
) -> Tuple[float, np.ndarray]:
    """Compute normalized abdominal depth score AND return the masked [0, 1] depth map."""
    processor, model, device = _load_depth_v2_model(model_id=model_id)

    try:
        import torch
        import torch.nn.functional as F

        pil_img = Image.fromarray(image_rgb)
        inputs = processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            predicted_depth = outputs.predicted_depth

        img_h, img_w = image_rgb.shape[:2]
        interpolated = F.interpolate(
            predicted_depth.unsqueeze(1),
            size=(img_h, img_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        depth_map = interpolated.detach().cpu().numpy().astype(np.float32)
    except Exception as exc:
        raise DepthEstimationError(f"การประมวลผล Depth Anything V2 ล้มเหลว: {exc}") from exc

    person_mask = binary_mask == 1
    if not np.any(person_mask):
        raise DepthEstimationError("ไม่พบพื้นที่ตัวบุคคล (Mask == 1) สำหรับ Normalize ค่าความลึก")

    person_depths = depth_map[person_mask]
    d_min = float(np.min(person_depths))
    d_max = float(np.max(person_depths))

    depth_norm = np.zeros_like(depth_map, dtype=np.float32)
    if math.isclose(d_max, d_min, rel_tol=1e-7, abs_tol=1e-7):
        return 0.0, depth_norm

    # Normalize เฉพาะบริเวณที่เป็นตัวคน (Mask == 1)
    depth_norm[person_mask] = (depth_map[person_mask] - d_min) / (d_max - d_min)

    # ดึงค่าความนูนเฉลี่ยบริเวณแถบเอว (y_waist ± 10 px) ภายในตัวบุคคล
    y_start = max(0, y_waist - band_half_px)
    y_end = min(img_h, y_waist + band_half_px + 1)

    waist_band_mask = person_mask[y_start:y_end, :]
    waist_band_depth = depth_norm[y_start:y_end, :]

    if not np.any(waist_band_mask):
        raise DepthEstimationError(
            f"ไม่พบพิกเซลของตัวบุคคลในแถบเอว y=[{y_start}, {y_end}]"
        )

    score = float(np.mean(waist_band_depth[waist_band_mask]))
    return score, depth_norm


def estimate_abdominal_depth_v2(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    y_waist: int,
    band_half_px: int = DEPTH_WAIST_BAND_HALF_PX,
    model_id: str = DEPTH_V2_MODEL_ID,
) -> float:
    """Compute normalized abdominal protrusion score using Depth Anything V2."""
    score, _ = estimate_abdominal_depth_v2_with_map(
        image_rgb=image_rgb,
        binary_mask=binary_mask,
        y_waist=y_waist,
        band_half_px=band_half_px,
        model_id=model_id,
    )
    return score


def save_depth_map_overlay(
    image_rgb: np.ndarray,
    depth_norm: np.ndarray,
    binary_mask: np.ndarray,
    y_waist: int,
    band_half_px: int,
    abdominal_depth_score: float,
    output_dir: Union[str, Path],
    filename: str = "depth_map.jpg",
) -> str:
    """Render and save a visual 3D Depth Map heatmap (Inferno) with waist band & score."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    img_h, img_w = image_rgb.shape[:2]
    depth_u8 = np.clip(depth_norm * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)

    # Dim grayscale background so the colored 3D person depth stands out clearly
    gray_bg = cv2.cvtColor(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2BGR)
    canvas = (gray_bg.astype(np.float32) * 0.35).astype(np.uint8)
    person_mask = binary_mask == 1
    canvas[person_mask] = heatmap_bgr[person_mask]

    # Highlight waist band (y_waist ± band_half_px) across the person
    y_start = max(0, y_waist - band_half_px)
    y_end = min(img_h - 1, y_waist + band_half_px)
    xs = np.flatnonzero(binary_mask[y_waist] > 0)
    if xs.size > 0:
        xl, xr = int(xs[0]), int(xs[-1])
        cv2.rectangle(canvas, (xl, y_start), (xr, y_end), (255, 255, 0), 2)

    scale_factor = max(0.5, min(1.4, img_w / 900.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65 * scale_factor
    font_thick = max(1, int(round(2 * scale_factor)))
    pad = max(4, int(6 * scale_factor))
    margin_right = 16

    def _draw_right_label(text: str, y: int, bg_bgr: Tuple[int, int, int]) -> None:
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_thick)
        tx = max(pad, img_w - tw - pad - margin_right)
        ty = int(np.clip(y, th + 2 * pad, img_h - baseline - pad))
        cv2.rectangle(canvas, (tx - pad, ty - th - pad), (tx + tw + pad, ty + baseline + pad), bg_bgr, -1)
        cv2.putText(canvas, text, (tx, ty), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)

    _draw_right_label("DEPTH ANYTHING V2 (FRONT)", int(34 * scale_factor), (40, 40, 40))

    row_step = int(38 * scale_factor)
    bottom_y = img_h - int(18 * scale_factor)
    _draw_right_label("Bright = Closer / Protruding", bottom_y, (60, 60, 60))
    _draw_right_label(
        f"Abdominal Depth Score: {abdominal_depth_score:.4f}",
        bottom_y - row_step,
        (0, 90, 220),
    )

    out_file = out_path / filename
    cv2.imwrite(str(out_file), canvas)
    return str(out_file)


# ---------------------------------------------------------------------------
# 5. Debug Visualization
# ---------------------------------------------------------------------------
def render_debug_overlay(
    image_rgb: np.ndarray,
    analysis: ViewAnalysis,
    user_height_cm: float,
    title: Optional[str] = None,
) -> np.ndarray:
    """Render a debug overlay showing segmentation mask, measurement lines, and cm labels.

    Args:
        image_rgb: Original EXIF-corrected RGB image.
        analysis: ViewAnalysis produced by `analyze_single_view`.
        user_height_cm: User height in cm (displayed on the vertical height bar).
        title: Optional header text.

    Returns:
        Annotated BGR image (ready for `cv2.imwrite`).
    """
    canvas = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    img_h, img_w = canvas.shape[:2]

    # 1. Semi-transparent Segmentation Mask overlay (Cyan-Green tint)
    mask_color = np.zeros_like(canvas, dtype=np.uint8)
    mask_color[analysis.binary_mask == 1] = (180, 220, 60)  # BGR
    canvas = cv2.addWeighted(canvas, 0.72, mask_color, 0.28, 0)

    # Dynamic scaling for fonts and line thickness based on image resolution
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
            canvas,
            text,
            (tx, ty),
            font,
            font_scale,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA,
        )

    # 2. Vertical Height Bar (H_px -> user_height_cm if provided)
    bar_x = max(20, int(0.05 * img_w))
    height_color = (255, 200, 0)  # Cyan-Blue BGR
    cv2.line(canvas, (bar_x, analysis.y_top), (bar_x, analysis.y_bottom), height_color, line_thick)
    tick = max(8, int(12 * scale_factor))
    cv2.line(canvas, (bar_x - tick, analysis.y_top), (bar_x + tick, analysis.y_top), height_color, line_thick)
    cv2.line(canvas, (bar_x - tick, analysis.y_bottom), (bar_x + tick, analysis.y_bottom), height_color, line_thick)
    height_label = (
        f"H: {user_height_cm:.1f} cm ({analysis.height_px:.0f} px)"
        if user_height_cm is not None
        else f"H: {analysis.height_px:.0f} px"
    )

    # 3. Horizontal Measurement Lines (clean lines only — labels go in bottom-left legend)
    measurements = [
        ("Shoulder", analysis.shoulder, (255, 140, 0)),   # Blue-ish BGR
        ("Waist", analysis.waist, (0, 60, 255)),        # Red-Orange BGR
        ("Hip", analysis.hip, (200, 0, 200)),           # Magenta BGR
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

    # Draw Legend at bottom-right corner so measurement lines and height bar stay unobstructed
    row_step = int(38 * scale_factor)
    margin_right = 16
    bottom_y = img_h - int(18 * scale_factor)
    for idx, (text, bg_color) in enumerate(reversed(legend_rows)):
        _draw_label(text, margin_right, bottom_y - idx * row_step, bg_color, align_right=True)

    # 4. Highlight Wrists & Shoulders for Hands-on-Head inspection
    for name, (lx, ly, vis) in analysis.key_landmarks_px.items():
        if vis < 0.3:
            continue
        dot_color = (0, 255, 0) if "wrist" in name else (0, 255, 255)
        cv2.circle(canvas, (lx, ly), max(5, int(7 * scale_factor)), dot_color, -1)

    # 5. Header & Hands-on-Head Status Badge (top-right)
    header_text = title or f"EvalFat AI Debug | View: {analysis.view_name.upper()}"
    _draw_label(header_text, margin_right, int(34 * scale_factor), (40, 40, 40), align_right=True)

    badge_text = (
        "Hands on Head: PASS" if analysis.hands_on_head_passed else "Hands on Head: FAIL"
    )
    badge_color = (40, 150, 40) if analysis.hands_on_head_passed else (30, 30, 210)
    _draw_label(badge_text, margin_right, int(72 * scale_factor), badge_color, align_right=True)

    return canvas


def save_debug_overlays(
    front_rgb: np.ndarray,
    side_rgb: np.ndarray,
    front_analysis: ViewAnalysis,
    side_analysis: ViewAnalysis,
    user_height_cm: Optional[float],
    output_dir: Union[str, Path],
    prefix: str = "debug",
) -> Dict[str, str]:
    """Save front, side, and combined side-by-side debug overlay images to disk.

    Args:
        front_rgb: EXIF-corrected front RGB image.
        side_rgb: EXIF-corrected side RGB image.
        front_analysis: ViewAnalysis for front image.
        side_analysis: ViewAnalysis for side image.
        user_height_cm: User height in centimeters.
        output_dir: Directory where debug PNG/JPG files will be saved.
        prefix: Filename prefix.

    Returns:
        Dictionary with saved file paths ("front", "side", "combined").
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    front_overlay = render_debug_overlay(
        front_rgb, front_analysis, user_height_cm, title="FRONT VIEW"
    )
    side_overlay = render_debug_overlay(
        side_rgb, side_analysis, user_height_cm, title="SIDE VIEW"
    )

    front_file = out_path / f"{prefix}_front.jpg"
    side_file = out_path / f"{prefix}_side.jpg"
    combined_file = out_path / f"{prefix}_combined.jpg"

    cv2.imwrite(str(front_file), front_overlay)
    cv2.imwrite(str(side_file), side_overlay)

    # Combine side-by-side by matching heights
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
    combined = np.hstack([f_resized, s_resized])
    cv2.imwrite(str(combined_file), combined)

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


# Standard MediaPipe 33-landmark Pose skeleton connections
POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)


def render_mediapipe_pose(
    image_rgb: np.ndarray,
    analysis: ViewAnalysis,
    title: Optional[str] = None,
    visibility_threshold: float = 0.3,
) -> np.ndarray:
    """Render the MediaPipe 33-point Pose skeleton + joints on top of the person image."""
    canvas = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    img_h, img_w = canvas.shape[:2]

    scale_factor = max(0.5, min(1.4, img_w / 900.0))
    bone_thick = max(2, int(round(3 * scale_factor)))
    joint_radius = max(4, int(round(6 * scale_factor)))

    pts = analysis.all_landmarks_px
    if pts:
        # Draw skeleton bones
        for start_idx, end_idx in POSE_CONNECTIONS:
            if start_idx < len(pts) and end_idx < len(pts):
                x1, y1, v1 = pts[start_idx]
                x2, y2, v2 = pts[end_idx]
                if v1 >= visibility_threshold and v2 >= visibility_threshold:
                    cv2.line(canvas, (x1, y1), (x2, y2), (0, 230, 255), bone_thick, cv2.LINE_AA)

        # Draw landmark joints
        for idx, (lx, ly, vis) in enumerate(pts):
            if vis < visibility_threshold:
                continue
            if idx in (LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER, LM_LEFT_HIP, LM_RIGHT_HIP):
                color = (0, 80, 255)   # Orange-Red for key torso landmarks
            elif idx in (LM_LEFT_WRIST, LM_RIGHT_WRIST):
                color = (0, 255, 0)    # Green for wrists
            else:
                color = (255, 255, 255)
            cv2.circle(canvas, (lx, ly), joint_radius, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (lx, ly), joint_radius, (30, 30, 30), 1, cv2.LINE_AA)

    header = title or f"MEDIAPIPE POSE | {analysis.view_name.upper()}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65 * scale_factor
    font_thick = max(1, int(round(2 * scale_factor)))
    (tw, th), baseline = cv2.getTextSize(header, font, font_scale, font_thick)
    pad = max(4, int(6 * scale_factor))
    tx = max(pad, img_w - tw - pad - 16)
    ty = max(th + 2 * pad, int(34 * scale_factor))
    cv2.rectangle(canvas, (tx - pad, ty - th - pad), (tx + tw + pad, ty + baseline + pad), (40, 40, 40), -1)
    cv2.putText(canvas, header, (tx, ty), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)

    return canvas


def save_mediapipe_overlays(
    front_rgb: np.ndarray,
    side_rgb: np.ndarray,
    front_analysis: ViewAnalysis,
    side_analysis: ViewAnalysis,
    output_dir: Union[str, Path],
) -> Dict[str, str]:
    """Save MediaPipe pose skeleton images (front, side, combined) to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mp_front = render_mediapipe_pose(front_rgb, front_analysis, title="MEDIAPIPE POSE - FRONT")
    mp_side = render_mediapipe_pose(side_rgb, side_analysis, title="MEDIAPIPE POSE - SIDE")

    front_file = out_path / "mediapipe_front.jpg"
    side_file = out_path / "mediapipe_side.jpg"
    combined_file = out_path / "mediapipe_combined.jpg"

    cv2.imwrite(str(front_file), mp_front)
    cv2.imwrite(str(side_file), mp_side)

    target_h = min(mp_front.shape[0], mp_side.shape[0])
    f_resized = cv2.resize(
        mp_front,
        (max(1, int(mp_front.shape[1] * target_h / mp_front.shape[0])), target_h),
        interpolation=cv2.INTER_AREA,
    )
    s_resized = cv2.resize(
        mp_side,
        (max(1, int(mp_side.shape[1] * target_h / mp_side.shape[0])), target_h),
        interpolation=cv2.INTER_AREA,
    )
    cv2.imwrite(str(combined_file), np.hstack([f_resized, s_resized]))

    return {
        "mediapipe_front": str(front_file),
        "mediapipe_side": str(side_file),
        "mediapipe_combined": str(combined_file),
    }


def create_next_test_dir(
    base_dir: Union[str, Path] = "results",
    prefix: str = "test_",
) -> Path:
    """Create and return the next sequentially numbered test folder (e.g. results/test_1, test_2)."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)

    existing_nums: List[int] = []
    for item in base.iterdir():
        if item.is_dir() and item.name.startswith(prefix):
            suffix = item.name[len(prefix):]
            if suffix.isdigit():
                existing_nums.append(int(suffix))

    next_num = (max(existing_nums) + 1) if existing_nums else 1
    next_dir = base / f"{prefix}{next_num}"
    next_dir.mkdir(parents=True, exist_ok=True)
    return next_dir


def format_result_summary_txt(
    result: Dict[str, Any],
    front_image_path: Union[str, Path] = "",
    side_image_path: Union[str, Path] = "",
) -> str:
    """Format the pipeline result dict into a clean, human-readable Thai text report."""
    lines: List[str] = []
    sep = "=" * 62
    sub = "-" * 62

    mode_raw = result.get("mode", "hands_on_head")
    mode_label = (
        "ยืนตรงแขนแนบลำตัว (Standing Straight)"
        if mode_raw == "standing_straight"
        else "ยกมือจับหัว (Hands on Head)"
    )

    lines.append(sep)
    lines.append("          EvalFat AI — สรุปผลวิเคราะห์สัดส่วนร่างกาย")
    lines.append(sep)
    lines.append(f"โหมดที่ใช้       : {mode_label}")
    if front_image_path:
        lines.append(f"รูปหน้าตรง       : {front_image_path}")
    if side_image_path:
        lines.append(f"รูปด้านข้าง       : {side_image_path}")

    if result.get("status") != "success":
        err = result.get("error") or {}
        lines.append(f"สถานะ           : ล้มเหลว ({err.get('code', 'ERROR')})")
        lines.append(f"รายละเอียด       : {err.get('message', '-')}")
        lines.append(sep)
        return "\n".join(lines) + "\n"

    lines.append("สถานะ           : สำเร็จ (SUCCESS)")

    qc = result.get("quality_checks") or {}
    feat = result.get("features") or {}
    raw = result.get("raw_measurements") or {}
    warnings = result.get("warnings") or []

    # 1. คุณภาพภาพและท่าทาง
    lines.append("")
    lines.append("[1] การตรวจสอบท่าทางและคุณภาพภาพ")
    lines.append(sub)
    if "standing_straight_passed" in qc:
        posture_ok = qc.get("standing_straight_passed", False)
        lines.append(f"  ท่ายืนตรง         : {'ผ่าน (PASS)' if posture_ok else 'ไม่ผ่าน (FAIL)'}")
        lines.append(f"    - หน้าตรง       : {qc.get('standing_straight_front_detail', '-')}")
        lines.append(f"    - ด้านข้าง       : {qc.get('standing_straight_side_detail', '-')}")
    else:
        posture_ok = qc.get("hands_on_head_passed", False)
        lines.append(f"  ท่ายกมือจับหัว     : {'ผ่าน (PASS)' if posture_ok else 'ไม่ผ่าน (FAIL)'}")
        lines.append(f"    - หน้าตรง       : {qc.get('hands_on_head_front_detail', '-')}")
        lines.append(f"    - ด้านข้าง       : {qc.get('hands_on_head_side_detail', '-')}")

    f_blur = "คมชัด" if not qc.get("front_is_blurry") else "ภาพเบลอ"
    s_blur = "คมชัด" if not qc.get("side_is_blurry") else "ภาพเบลอ"
    lines.append(f"  ความคมชัดหน้าตรง  : {f_blur} (คะแนน {qc.get('front_blur_score', 0):.1f})")
    lines.append(f"  ความคมชัดด้านข้าง  : {s_blur} (คะแนน {qc.get('side_blur_score', 0):.1f})")
    if warnings:
        lines.append("  คำเตือน          :")
        for w in warnings:
            lines.append(f"    * {w}")

    # 2. สัดส่วนแบบอัตราส่วน (Scale-Invariant)
    lines.append("")
    lines.append("[2] สัดส่วนร่างกายแบบอัตราส่วน (ใช้เทรน ML ได้แม้ไม่ใส่ส่วนสูง)")
    lines.append(sub)
    w_f_r = feat.get("waist_to_height_front", 0.0)
    w_s_r = feat.get("waist_to_height_side", 0.0)
    sh_r = feat.get("shoulder_to_height", 0.0)
    hip_r = feat.get("hip_to_height", 0.0)
    d_w_r = feat.get("waist_depth_to_width_ratio", 0.0)
    norm_area = feat.get("normalized_elliptical_area", 0.0)
    v_taper = feat.get("v_taper_ratio", 0.0)

    lines.append(f"  ความกว้างเอวหน้าตรง / ส่วนสูง    : {w_f_r:.4f}  ({w_f_r * 100:.2f}% ของส่วนสูง)")
    lines.append(f"  ความหนาพุงด้านข้าง / ส่วนสูง     : {w_s_r:.4f}  ({w_s_r * 100:.2f}% ของส่วนสูง)")
    lines.append(f"  ความกว้างไหล่ / ส่วนสูง          : {sh_r:.4f}  ({sh_r * 100:.2f}% ของส่วนสูง)")
    lines.append(f"  ความกว้างสะโพก / ส่วนสูง        : {hip_r:.4f}  ({hip_r * 100:.2f}% ของส่วนสูง)")
    lines.append(f"  อัตราส่วนความหนาพุงต่อความกว้างเอว : {d_w_r:.4f}  (ยิ่งใกล้ 1.0 ยิ่งทรงกลม)")
    lines.append(f"  พื้นที่หน้าตัดเอวปรับสัดส่วน       : {norm_area:.6f}")
    v_note = "ไหล่กว้างกว่าสะโพก" if v_taper >= 1.0 else "สะโพกกว้างกว่าไหล่"
    lines.append(f"  สัดส่วน V-Taper (ไหล่/สะโพก)    : {v_taper:.4f}  ({v_note})")

    # 3. สัดส่วนจริงหน่วยเซนติเมตร
    lines.append("")
    lines.append("[3] สัดส่วนจริง (หน่วยเซนติเมตร)")
    lines.append(sub)
    if feat.get("user_height_cm") is not None:
        lines.append(f"  ส่วนสูงที่ใช้คำนวณ              : {feat['user_height_cm']:.1f} ซม.")
        lines.append(f"  ความกว้างไหล่ (หน้าตรง)         : {feat['w_shoulder_cm']:.2f} ซม.")
        lines.append(f"  ความกว้างเอว (หน้าตรง)          : {feat['w_front_cm']:.2f} ซม.")
        lines.append(f"  ความหนาพุง (ด้านข้าง)           : {feat['w_side_cm']:.2f} ซม.")
        lines.append(f"  ความกว้างสะโพก (หน้าตรง)        : {feat['w_hip_cm']:.2f} ซม.")
        lines.append(
            f"  พื้นที่หน้าตัดเอวทรงวงรี          : {feat['elliptical_area_cm2']:.2f} ตร.ซม. "
            f"({feat['elliptical_area_m2']:.6f} ตร.ม.)"
        )
    else:
        lines.append("  (ไม่ได้ระบุส่วนสูง — หากต้องการดูหน่วย ซม. ให้ใส่ค่า USER_HEIGHT_CM ใน detect.py)")

    # 4. ความนูนหน้าท้อง 3 มิติ (Depth Anything V2)
    lines.append("")
    lines.append("[4] ความนูนหน้าท้อง 3 มิติ (Depth Anything V2)")
    lines.append(sub)
    depth_score = feat.get("abdominal_depth_score")
    if depth_score is not None:
        lines.append(
            f"  คะแนนความนูนหน้าท้อง            : {depth_score:.4f}  "
            f"({depth_score * 100:.1f}% จากสเกล 0-100%; ยิ่งสูงยิ่งนูน)"
        )
    else:
        lines.append("  (ปิดใช้งาน — เปิดได้โดยตั้ง USE_DEPTH_V2 = True ใน detect.py)")

    # 5. ค่าดิบเป็นพิกเซล
    front_raw = raw.get("front") or {}
    side_raw = raw.get("side") or {}
    lines.append("")
    lines.append("[5] ค่าที่วัดได้จากภาพ (หน่วยพิกเซล)")
    lines.append(sub)
    lines.append(
        f"  ภาพหน้าตรง : สูง {front_raw.get('H_px', 0):.0f} px | "
        f"ไหล่ {front_raw.get('W_shoulder_px', 0):.0f} px | "
        f"เอว {front_raw.get('W_front_px', 0):.0f} px | "
        f"สะโพก {front_raw.get('W_hip_px', 0):.0f} px"
    )
    lines.append(
        f"  ภาพด้านข้าง : สูง {side_raw.get('H_px', 0):.0f} px | "
        f"ไหล่ {side_raw.get('W_shoulder_px', 0):.0f} px | "
        f"พุง/เอว {side_raw.get('W_side_px', 0):.0f} px | "
        f"สะโพก {side_raw.get('W_hip_px', 0):.0f} px"
    )

    # 6. ตารางฟีเจอร์ 12 คอลัมน์สำหรับโมเดล BodyFat ML
    ml_table = result.get("ml_table")
    if ml_table:
        lines.append("")
        lines.append("[6] ตารางฟีเจอร์ 12 คอลัมน์ (หน่วยเส้นรอบวง = ซม. | พร้อมส่งเข้าโมเดล ML)")
        lines.append(sub)
        col_desc = [
            ("Age", "อายุ", "ปี"),
            ("Chest", "รอบอก", "ซม."),
            ("Abdomen", "รอบพุง/เอว", "ซม."),
            ("Hip", "รอบสะโพก", "ซม."),
            ("Thigh", "รอบต้นขา", "ซม."),
            ("Biceps", "รอบต้นแขน", "ซม."),
            ("Forearm", "รอบปลายแขน", "ซม."),
            ("Wrist", "รอบข้อมือ", "ซม."),
            ("BMI", "ดัชนีมวลกาย (BMI)", "กก./ตร.ม."),
            ("WHtR", "รอบเอว / ส่วนสูง (WHtR)", "อัตราส่วน"),
            ("Navy_BF", "ไขมันสูตร US Navy (Navy_BF)", "%"),
            ("Lean_Index", "ดัชนีมวลกล้ามเนื้อ (Lean_Index)", "อัตราส่วน"),
        ]
        for key, th_name, unit in col_desc:
            val = ml_table.get(key)
            val_str = f"{val}" if val is not None else "-"
            lines.append(f"  {key:<11} ({th_name:<28}) : {val_str} {unit if val is not None else ''}".rstrip())
        if ml_table.get("_Neck_cm") is not None:
            lines.append(f"  (หมายเหตุ: รอบคอที่ใช้คำนวณ Navy_BF & Lean_Index = {ml_table['_Neck_cm']} ซม.)")

    lines.append(sep)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Pipeline Entry Point
# ---------------------------------------------------------------------------
def extract_body_features(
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
    debug_prefix: str = "evalfat_debug",
    raise_on_error: bool = False,
) -> Dict[str, Any]:
    """Run the full EvalFat AI Vision-Only feature extraction pipeline.

    Args:
        front_image_path: Path to the front-view body photo.
        side_image_path: Path to the side-view body photo.
        user_height_cm: Optional user height in cm. If None, computes scale-invariant
            ratios (waist-to-height, normalized elliptical area, V-taper) without cm calibration.
        use_depth_v2: If True, compute `abdominal_depth_score` via Depth Anything V2.
        min_detection_confidence: MediaPipe Pose minimum detection confidence (default: 0.65).
        model_complexity: MediaPipe Pose model complexity (0, 1, or 2).
        blur_threshold: Laplacian variance threshold to flag blurry images.
        reject_blurry: If True, abort with IMAGE_QUALITY_ERROR when an image is blurry.
        debug_output_dir: Optional directory path to save debug overlay images.
        debug_prefix: Filename prefix for saved debug overlays.
        raise_on_error: If True, re-raise VisionPipelineError instead of returning an error dict.

    Returns:
        JSON-serializable dictionary ready for downstream ML models (Extra Trees / GPR).
    """
    try:
        height_cm: Optional[float] = None
        if user_height_cm is not None:
            if not isinstance(user_height_cm, (int, float)) or user_height_cm <= 0:
                raise VisionPipelineError(
                    f"ค่าส่วนสูง user_height_cm ต้องมากกว่า 0 (ได้รับ {user_height_cm})",
                    code="INVALID_INPUT",
                )
            height_cm = float(user_height_cm)

        # 1. Load & EXIF-correct both images
        front_rgb = load_image_with_exif(front_image_path)
        side_rgb = load_image_with_exif(side_image_path)

        # 2. MediaPipe Pose + Segmentation (supports both mp.solutions and mp.tasks)
        with _UnifiedPoseDetector(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
        ) as pose_detector:
            front_res = analyze_single_view(
                image_rgb=front_rgb,
                user_height_cm=height_cm,
                view_name="front",
                pose_detector=pose_detector,
                blur_threshold=blur_threshold,
                reject_blurry=reject_blurry,
            )
            side_res = analyze_single_view(
                image_rgb=side_rgb,
                user_height_cm=height_cm,
                view_name="side",
                pose_detector=pose_detector,
                blur_threshold=blur_threshold,
                reject_blurry=reject_blurry,
            )

        # 3. Scale-Invariant Ratios (คำนวณได้เสมอแม้ไม่ระบุส่วนสูง)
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

        # Calibrated cm metrics (คำนวณเมื่อมีการระบุ user_height_cm)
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

        # 4. Optional Depth Anything V2
        abdominal_depth_score: Optional[float] = None
        depth_norm_map: Optional[np.ndarray] = None
        if use_depth_v2:
            abdominal_depth_score, depth_norm_map = estimate_abdominal_depth_v2_with_map(
                image_rgb=front_rgb,
                binary_mask=front_res.binary_mask,
                y_waist=front_res.waist.y,
                band_half_px=DEPTH_WAIST_BAND_HALF_PX,
            )

        # Collect non-fatal warnings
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

        # 5. Optional Debug Overlay export
        debug_files: Optional[Dict[str, str]] = None
        if debug_output_dir is not None:
            debug_files = save_debug_overlays(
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
            "error": None,
            "warnings": warnings,
            "ml_table": ml_table,
            # ML-ready flat feature vector (Extra Trees / GPR)
            "features": {
                "user_height_cm": round(height_cm, 4) if height_cm is not None else None,
                # Scale-invariant features (ใช้งานได้เสมอแม้ไม่ระบุส่วนสูง)
                "waist_to_height_front": round(waist_to_height_front, 6),
                "waist_to_height_side": round(waist_to_height_side, 6),
                "shoulder_to_height": round(shoulder_to_height, 6),
                "hip_to_height": round(hip_to_height, 6),
                "waist_depth_to_width_ratio": round(waist_depth_to_width_ratio, 6),
                "normalized_elliptical_area": round(normalized_elliptical_area, 6),
                "v_taper_ratio": round(v_taper_ratio, 4),
                # Real-world cm features (มีค่าเมื่อระบุ user_height_cm)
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
                "hands_on_head_passed": bool(
                    front_res.hands_on_head_passed and side_res.hands_on_head_passed
                ),
                "hands_on_head_front": front_res.hands_on_head_passed,
                "hands_on_head_side": side_res.hands_on_head_passed,
                "hands_on_head_front_detail": front_res.hands_on_head_detail,
                "hands_on_head_side_detail": side_res.hands_on_head_detail,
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
            "error": {
                "code": exc.code,
                "message": exc.message,
            },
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
            "error": {
                "code": "UNEXPECTED_ERROR",
                "message": f"เกิดข้อผิดพลาดที่ไม่คาดคิด: {exc}",
            },
            "warnings": [],
            "features": None,
            "quality_checks": None,
            "raw_measurements": None,
            "debug_files": None,
        }


# ---------------------------------------------------------------------------
# CLI Interface
# ---------------------------------------------------------------------------
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EvalFat AI — Vision-Only Biometric Feature Extraction Pipeline"
    )
    parser.add_argument("--front", required=True, help="Path to front-view image")
    parser.add_argument("--side", required=True, help="Path to side-view image")
    parser.add_argument(
        "--height",
        type=float,
        required=False,
        default=None,
        help="Optional user height in cm (omit for scale-invariant ratio features only)",
    )
    parser.add_argument(
        "--use-depth-v2",
        action="store_true",
        help="Enable Depth Anything V2 abdominal depth score extraction",
    )
    parser.add_argument(
        "--reject-blurry",
        action="store_true",
        help="Abort with error if input images fail sharpness check",
    )
    parser.add_argument(
        "--debug-dir",
        default=None,
        help="Directory to save debug overlay images",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    output = extract_body_features(
        front_image_path=args.front,
        side_image_path=args.side,
        user_height_cm=args.height,
        use_depth_v2=args.use_depth_v2,
        reject_blurry=args.reject_blurry,
        debug_output_dir=args.debug_dir,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
