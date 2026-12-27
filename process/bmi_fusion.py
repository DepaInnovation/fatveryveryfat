"""
EvalFat AI — Phase 2: Dual-Branch Zero-Input BMI Estimator + Inverse-Variance Late Fusion
=========================================================================================

ท่อทำนายค่า BMI โดยไม่ต้องกรอกน้ำหนักและส่วนสูง ประกอบด้วย 2 สาย:
  1. Branch 1 (BMI_body): สกัดอัตราส่วนไร้หน่วย (Scale-Invariant Ratios) จาก MediaPipe Pose
     แล้วทำนายด้วยโมเดลที่เทรนบน VisualBMI (`benchmark_outputs/bmi_dual_branch/bmi_body/`)
  2. Branch 2 (BMI_face): ตรวจจับและครอปใบหน้าอัตโนมัติ + Vision Transformer (`face-to-bmi-vit`)
     จาก `models/face_to_bmi_vit.pth` (หากยังไม่มีไฟล์ Weight จะแจ้งตรงๆ โดยไม่สุ่มค่าหลอก)
  3. Late Fusion (Bates & Granger, 1969):
     w_body = (1 / MSE_body) / (1 / MSE_body + 1 / MSE_face), w_face = 1 - w_body
     BMI_fused = w_body * BMI_body + w_face * BMI_face
  4. Quality Gate & Fallback:
     ตรวจ Landmark Confidence > 0.65 และการตรวจจับใบหน้า หากสายใดไม่ผ่านจะสลับใช้สายที่ผ่าน
     ด้วยน้ำหนัก 1.0 อัตโนมัติพร้อมคำเตือน (ไม่แครช)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import joblib
import numpy as np
from PIL import Image

from process.core import (
    LM_LEFT_ELBOW,
    LM_LEFT_HIP,
    LM_LEFT_KNEE,
    LM_LEFT_SHOULDER,
    LM_LEFT_WRIST,
    LM_RIGHT_ELBOW,
    LM_RIGHT_HIP,
    LM_RIGHT_KNEE,
    LM_RIGHT_SHOULDER,
    LM_RIGHT_WRIST,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BMI_BODY_DIR = PROJECT_ROOT / "benchmark_outputs" / "bmi_dual_branch" / "bmi_body"
DEFAULT_FACE_VIT_WEIGHTS = PROJECT_ROOT / "models" / "face_to_bmi_vit.pth"

LM_LEFT_ANKLE = 27
LM_RIGHT_ANKLE = 28
MIN_LANDMARK_CONFIDENCE = 0.65
MIN_FACE_SIZE_PX = 48

BMI_BODY_FEATURE_COLUMNS: List[str] = [
    "is_female",
    "shoulder_width_norm",
    "hip_width_norm",
    "torso_length_norm",
    "shoulder_to_hip_ratio",
    "torso_to_shoulder_ratio",
    "left_arm_length_norm",
    "right_arm_length_norm",
    "left_leg_length_norm",
    "right_leg_length_norm",
    "body_area_proxy",
]


# ---------------------------------------------------------------------------
# 1. Branch 1: Scale-Invariant Body Ratios -> BMI_body
# ---------------------------------------------------------------------------
def _dist2d(p1: Tuple[int, int, float], p2: Tuple[int, int, float]) -> float:
    return math.hypot(float(p1[0] - p2[0]), float(p1[1] - p2[1]))


def extract_scale_invariant_body_ratios(
    all_landmarks_px: List[Tuple[int, int, float]],
    height_px: float,
    is_female: bool,
    *,
    w_front_px: Optional[float] = None,
    w_side_px: Optional[float] = None,
    mask_area_px: Optional[float] = None,
) -> Tuple[Dict[str, float], float]:
    """Compute scale-invariant body ratios and mean torso landmark confidence.

    All pixel units cancel out by normalizing against `height_px` (or `height_px ** 2`).
    """
    if len(all_landmarks_px) <= LM_RIGHT_ANKLE or height_px <= 0:
        raise ValueError("Invalid landmarks list or non-positive height_px.")

    pts = all_landmarks_px
    torso_vis = [
        pts[LM_LEFT_SHOULDER][2],
        pts[LM_RIGHT_SHOULDER][2],
        pts[LM_LEFT_HIP][2],
        pts[LM_RIGHT_HIP][2],
    ]
    mean_conf = float(np.mean(torso_vis))

    l_sh, r_sh = pts[LM_LEFT_SHOULDER], pts[LM_RIGHT_SHOULDER]
    l_el, r_el = pts[LM_LEFT_ELBOW], pts[LM_RIGHT_ELBOW]
    l_wr, r_wr = pts[LM_LEFT_WRIST], pts[LM_RIGHT_WRIST]
    l_hip, r_hip = pts[LM_LEFT_HIP], pts[LM_RIGHT_HIP]
    l_kn, r_kn = pts[LM_LEFT_KNEE], pts[LM_RIGHT_KNEE]
    l_an, r_an = pts[LM_LEFT_ANKLE], pts[LM_RIGHT_ANKLE]

    mid_sh = (0.5 * (l_sh[0] + r_sh[0]), 0.5 * (l_sh[1] + r_sh[1]), 1.0)
    mid_hip = (0.5 * (l_hip[0] + r_hip[0]), 0.5 * (l_hip[1] + r_hip[1]), 1.0)

    sh_w = _dist2d(l_sh, r_sh) / height_px
    hip_w = _dist2d(l_hip, r_hip) / height_px
    torso_len = math.hypot(mid_sh[0] - mid_hip[0], mid_sh[1] - mid_hip[1]) / height_px

    sh_to_hip = sh_w / max(hip_w, 1e-4)
    torso_to_sh = torso_len / max(sh_w, 1e-4)

    l_arm = (_dist2d(l_sh, l_el) + _dist2d(l_el, l_wr)) / height_px
    r_arm = (_dist2d(r_sh, r_el) + _dist2d(r_el, r_wr)) / height_px
    l_leg = (_dist2d(l_hip, l_kn) + _dist2d(l_kn, l_an)) / height_px
    r_leg = (_dist2d(r_hip, r_kn) + _dist2d(r_kn, r_an)) / height_px
    area_proxy = 0.5 * (sh_w + hip_w) * torso_len

    ratios: Dict[str, float] = {
        "is_female": 1.0 if is_female else 0.0,
        "shoulder_width_norm": sh_w,
        "hip_width_norm": hip_w,
        "torso_length_norm": torso_len,
        "shoulder_to_hip_ratio": sh_to_hip,
        "torso_to_shoulder_ratio": torso_to_sh,
        "left_arm_length_norm": l_arm,
        "right_arm_length_norm": r_arm,
        "left_leg_length_norm": l_leg,
        "right_leg_length_norm": r_leg,
        "body_area_proxy": area_proxy,
    }
    # Additional dimensionless silhouette ratios (reported for transparency)
    if w_front_px is not None:
        ratios["waist_width_to_height"] = float(w_front_px) / height_px
    if w_side_px is not None:
        ratios["waist_depth_to_height"] = float(w_side_px) / height_px
    if mask_area_px is not None:
        ratios["silhouette_area_to_h2"] = float(mask_area_px) / (height_px ** 2)

    return ratios, mean_conf


class BodyBMIEstimator:
    """Loads the trained `BMI_body` model from `benchmark_outputs/bmi_dual_branch/bmi_body/`."""

    def __init__(self, model_dir: Union[str, Path] = DEFAULT_BMI_BODY_DIR) -> None:
        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / "model_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(
                f"ไม่พบโมเดล BMI_body ที่ {cfg_path} (กรุณารัน train/train_bmi.py ก่อน)"
            )
        self.config: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.feature_columns: List[str] = list(self.config["features"])
        self.cv_mse: float = float(self.config["cv_mse"])
        self.cv_rmse: float = float(self.config["cv_rmse"])
        self.model = joblib.load(self.model_dir / self.config["model_file"])

    def predict(self, ratios: Dict[str, float]) -> Tuple[float, float]:
        """Return `(bmi_body_pred, cv_rmse_std)`."""
        X = np.array([[float(ratios[c]) for c in self.feature_columns]], dtype=np.float64)
        pred = float(np.asarray(self.model.predict(X)).reshape(-1)[0])
        return pred, self.cv_rmse


# ---------------------------------------------------------------------------
# 2. Branch 2: Auto Face Crop + Vision Transformer (`face-to-bmi-vit`)
# ---------------------------------------------------------------------------
def detect_and_crop_face(
    image_rgb: np.ndarray,
    all_landmarks_px: Optional[List[Tuple[int, int, float]]] = None,
    padding_ratio: float = 0.35,
) -> Tuple[Optional[np.ndarray], bool, str]:
    """Detect and crop the human face from a front-view RGB image.

    Uses OpenCV Haar Cascade frontal face detector first; if unavailable or missed,
    validates via MediaPipe facial landmarks (indices 0..10) requiring high visibility.
    """
    img_h, img_w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if not face_cascade.empty():
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(MIN_FACE_SIZE_PX, MIN_FACE_SIZE_PX),
        )
        if len(faces) > 0:
            # เลือกกรอบใบหน้าที่ใหญ่ที่สุด
            x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            pad_x = int(round(w * padding_ratio))
            pad_y = int(round(h * padding_ratio))
            x0 = max(0, int(x) - pad_x)
            y0 = max(0, int(y) - pad_y)
            x1 = min(img_w, int(x + w) + pad_x)
            y1 = min(img_h, int(y + h) + pad_y)
            crop = np.ascontiguousarray(image_rgb[y0:y1, x0:x1])
            return crop, True, "opencv_haar_face"

    # Fallback: MediaPipe facial landmarks (0..10) — ต้องมี visibility สูงจึงถือว่าเห็นใบหน้าชัด
    if all_landmarks_px and len(all_landmarks_px) >= 11:
        face_pts = all_landmarks_px[:11]
        vis_vals = [p[2] for p in face_pts]
        if float(np.mean(vis_vals)) >= MIN_LANDMARK_CONFIDENCE:
            xs = [p[0] for p in face_pts]
            ys = [p[1] for p in face_pts]
            fw = max(xs) - min(xs)
            fh = max(ys) - min(ys)
            box_size = max(fw, fh)
            if box_size >= MIN_FACE_SIZE_PX // 2:
                cx = int(round(0.5 * (min(xs) + max(xs))))
                cy = int(round(0.5 * (min(ys) + max(ys))))
                half = int(round(box_size * 1.15))
                x0 = max(0, cx - half)
                y0 = max(0, cy - half)
                x1 = min(img_w, cx + half)
                y1 = min(img_h, cy + half)
                if (x1 - x0) >= MIN_FACE_SIZE_PX and (y1 - y0) >= MIN_FACE_SIZE_PX:
                    crop = np.ascontiguousarray(image_rgb[y0:y1, x0:x1])
                    return crop, True, "mediapipe_face_landmarks"

    return None, False, "face_not_detected"


class FaceToBMIViTEstimator:
    """Wrapper for `face-to-bmi-vit` (ViT-B/16 via `timm` + `torchvision`).

    IMPORTANT: Never generates mock or random outputs. If pretrained weights are not
    present at `weights_path`, `self.available` is False and `predict()` returns None
    along with explicit instructions on how to obtain/place the weights.
    """

    def __init__(
        self,
        weights_path: Union[str, Path] = DEFAULT_FACE_VIT_WEIGHTS,
        model_arch: str = "vit_base_patch16_224",
        cv_mse: float = 12.25,  # default ~3.50² MAE/RMSE reference until calibrated on local validation
    ) -> None:
        self.weights_path = Path(weights_path)
        self.model_arch = model_arch
        self.cv_mse = cv_mse
        self.available = False
        self.unavailable_reason: Optional[str] = None
        self._model: Any = None
        self._transform: Any = None
        self._device: str = "cpu"
        self._try_load()

    def _try_load(self) -> None:
        if not self.weights_path.is_file():
            self.available = False
            self.unavailable_reason = (
                f"ยังไม่มีไฟล์ Pretrained Weights ของ face-to-bmi-vit ที่ '{self.weights_path}' — "
                "กรุณาโคลนและดาวน์โหลด/เทรน weight จาก https://github.com/liujie-zheng/face-to-bmi-vit "
                f"แล้ววางไฟล์ไว้ที่ '{self.weights_path}'"
            )
            return

        try:
            import timm
            import torch
            from torchvision import transforms

            if torch.cuda.is_available():
                self._device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"

            model = timm.create_model(self.model_arch, pretrained=False, num_classes=1)
            state = torch.load(str(self.weights_path), map_location=self._device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            elif isinstance(state, dict) and "model" in state:
                state = state["model"]
            model.load_state_dict(state, strict=False)
            model.to(self._device)
            model.eval()

            self._model = model
            self._transform = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            self.available = True
        except Exception as exc:
            self.available = False
            self.unavailable_reason = f"ไม่สามารถโหลด face-to-bmi-vit ได้: {exc}"

    def predict(
        self,
        front_image_rgb: np.ndarray,
        all_landmarks_px: Optional[List[Tuple[int, int, float]]] = None,
    ) -> Dict[str, Any]:
        """Detect face, crop, and predict `BMI_face` (returns None honestly if unavailable)."""
        face_crop, face_ok, face_method = detect_and_crop_face(front_image_rgb, all_landmarks_px)
        if not face_ok or face_crop is None:
            return {
                "available": False,
                "face_detected": False,
                "face_method": face_method,
                "bmi_face": None,
                "reason": "ตรวจจับใบหน้าไม่สำเร็จ (อาจใส่หน้ากากอนามัย หันข้าง หรือภาพโดนตัดขอบ)",
            }

        if not self.available or self._model is None:
            return {
                "available": False,
                "face_detected": True,
                "face_method": face_method,
                "bmi_face": None,
                "reason": self.unavailable_reason,
            }

        import torch

        pil_face = Image.fromarray(face_crop)
        tensor = self._transform(pil_face).unsqueeze(0).to(self._device)
        with torch.no_grad():
            pred = float(self._model(tensor).squeeze().detach().cpu().item())

        return {
            "available": True,
            "face_detected": True,
            "face_method": face_method,
            "bmi_face": round(pred, 4),
            "reason": None,
        }


# ---------------------------------------------------------------------------
# 3. Inverse-Variance Late Fusion (Bates & Granger, 1969) + Quality Gate
# ---------------------------------------------------------------------------
def compute_inverse_variance_weights(mse_body: float, mse_face: float) -> Tuple[float, float]:
    """Compute optimal Inverse-Variance weights (Bates & Granger, 1969)."""
    if mse_body <= 0 or mse_face <= 0:
        raise ValueError("MSE values must be strictly positive.")
    inv_b = 1.0 / mse_body
    inv_f = 1.0 / mse_face
    w_body = inv_b / (inv_b + inv_f)
    w_face = 1.0 - w_body
    return float(w_body), float(w_face)


def estimate_bmi_dual_branch(
    front_image_rgb: np.ndarray,
    all_landmarks_px: List[Tuple[int, int, float]],
    height_px: float,
    is_female: bool,
    *,
    w_front_px: Optional[float] = None,
    w_side_px: Optional[float] = None,
    mask_area_px: Optional[float] = None,
    body_estimator: Optional[BodyBMIEstimator] = None,
    face_estimator: Optional[FaceToBMIViTEstimator] = None,
    mse_face_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Run Branch 1 (BMI_body) + Branch 2 (BMI_face) with Quality Gate & Inverse-Variance Fusion."""
    warnings: List[str] = []

    b_est = body_estimator or BodyBMIEstimator()
    f_est = face_estimator or FaceToBMIViTEstimator()

    # Branch 1: Body Ratios + Landmark Confidence Quality Gate (> 0.65)
    ratios, landmark_conf = extract_scale_invariant_body_ratios(
        all_landmarks_px=all_landmarks_px,
        height_px=height_px,
        is_female=is_female,
        w_front_px=w_front_px,
        w_side_px=w_side_px,
        mask_area_px=mask_area_px,
    )
    body_passed = landmark_conf > MIN_LANDMARK_CONFIDENCE
    bmi_body: Optional[float] = None
    if body_passed:
        bmi_body, _ = b_est.predict(ratios)
    else:
        warnings.append(
            f"ความเชื่อมั่นจุดพิกัดร่างกายต่ำ ({landmark_conf:.2f} ≤ {MIN_LANDMARK_CONFIDENCE}) — ปิดสาย BMI_body"
        )

    # Branch 2: Face ViT + Face Detection Quality Gate
    face_res = f_est.predict(front_image_rgb, all_landmarks_px)
    face_passed = bool(face_res["available"] and face_res["bmi_face"] is not None)
    bmi_face: Optional[float] = face_res["bmi_face"]
    if not face_passed and face_res.get("reason"):
        warnings.append(str(face_res["reason"]))

    mse_body = b_est.cv_mse
    mse_face = float(mse_face_override) if mse_face_override is not None else f_est.cv_mse

    # Late Fusion + Automatic Fallback
    if body_passed and face_passed and bmi_body is not None and bmi_face is not None:
        w_body, w_face = compute_inverse_variance_weights(mse_body, mse_face)
        bmi_fused = w_body * bmi_body + w_face * bmi_face
        bmi_var = (w_body ** 2) * mse_body + (w_face ** 2) * mse_face
        fusion_status = "dual_branch_fused"
        confidence_reduced = False
    elif body_passed and bmi_body is not None:
        w_body, w_face = 1.0, 0.0
        bmi_fused = bmi_body
        bmi_var = mse_body
        fusion_status = "fallback_body_only"
        confidence_reduced = True
        warnings.append("สลับใช้สายลำตัว (BMI_body) น้ำหนัก 1.0 อัตโนมัติ — ความเชื่อมั่นลดลงกว่าการผสาน 2 สาย")
    elif face_passed and bmi_face is not None:
        w_body, w_face = 0.0, 1.0
        bmi_fused = bmi_face
        bmi_var = mse_face
        fusion_status = "fallback_face_only"
        confidence_reduced = True
        warnings.append("สลับใช้สายใบหน้า (BMI_face) น้ำหนัก 1.0 อัตโนมัติ — ความเชื่อมั่นลดลงกว่าการผสาน 2 สาย")
    else:
        return {
            "status": "error",
            "fusion_status": "both_branches_failed",
            "bmi_fused": None,
            "bmi_std": None,
            "bmi_body": None,
            "bmi_face": None,
            "weights": {"w_body": 0.0, "w_face": 0.0},
            "quality": {
                "landmark_confidence": round(landmark_conf, 4),
                "body_passed": body_passed,
                "face_detected": face_res["face_detected"],
                "face_passed": face_passed,
                "confidence_reduced": True,
            },
            "body_ratios": ratios,
            "warnings": warnings,
        }

    return {
        "status": "success",
        "fusion_status": fusion_status,
        "bmi_fused": round(float(bmi_fused), 4),
        "bmi_std": round(float(math.sqrt(max(bmi_var, 0.0))), 4),
        "bmi_body": round(float(bmi_body), 4) if bmi_body is not None else None,
        "bmi_face": round(float(bmi_face), 4) if bmi_face is not None else None,
        "weights": {"w_body": round(w_body, 4), "w_face": round(w_face, 4)},
        "quality": {
            "landmark_confidence": round(landmark_conf, 4),
            "body_passed": body_passed,
            "face_detected": face_res["face_detected"],
            "face_method": face_res["face_method"],
            "face_passed": face_passed,
            "confidence_reduced": confidence_reduced,
        },
        "body_ratios": {k: round(v, 6) for k, v in ratios.items()},
        "warnings": warnings,
    }
