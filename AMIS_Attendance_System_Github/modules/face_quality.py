"""Face quality filtering module to reject tiny, blurry, poorly lit, or occluded crops."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config


@dataclass
class FaceQualityResult:
    """Structured quality assessment outcome for a single detected face."""

    passed: bool
    blur_score: float
    brightness: float
    face_width: int
    face_height: int
    landmark_spread_ratio: float
    quality_score: float
    reasons: List[str] = field(default_factory=list)


def compute_laplacian_blur(gray_crop: np.ndarray) -> float:
    """Compute focus sharpness via variance of the Laplacian operator."""
    if gray_crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())


def assess_face_quality(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    landmarks: Optional[np.ndarray] = None,
    min_size_px: int = config.MIN_FACE_SIZE_PX,
    min_blur_var: float = config.MIN_BLUR_LAPLACIAN_VAR,
    min_brightness: float = config.MIN_BRIGHTNESS,
    max_brightness: float = config.MAX_BRIGHTNESS,
    min_landmark_ratio: float = config.MIN_LANDMARK_SPREAD_RATIO,
) -> FaceQualityResult:
    """Evaluate whether a detected face is suitable for embedding/recognition.

    Checks:
      1. Minimum pixel width and height (rejects distant/tiny faces).
      2. Laplacian variance (rejects motion-blurred or out-of-focus faces).
      3. Mean intensity (rejects severely underexposed or overexposed crops).
      4. Inter-ocular landmark spread relative to box width (rejects extreme
         side profiles or partially occluded/collapsed detections).
    """
    img_h, img_w = image.shape[:2]
    x, y, w, h = bbox

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)

    reasons: List[str] = []
    if x2 <= x1 or y2 <= y1:
        return FaceQualityResult(
            passed=False,
            blur_score=0.0,
            brightness=0.0,
            face_width=max(0, w),
            face_height=max(0, h),
            landmark_spread_ratio=0.0,
            quality_score=0.0,
            reasons=["out_of_bounds"],
        )

    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

    # Normalize crop to a fixed reference scale before Laplacian so sharpness
    # thresholds behave consistently across near and mid-distance faces.
    if gray.shape[0] >= 16 and gray.shape[1] >= 16:
        norm_gray = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    else:
        norm_gray = gray

    blur_score = compute_laplacian_blur(norm_gray)
    brightness = float(np.mean(gray))

    if w < min_size_px or h < min_size_px:
        reasons.append(f"too_small({w}x{h}<{min_size_px})")

    if blur_score < min_blur_var:
        reasons.append(f"blurry({blur_score:.1f}<{min_blur_var:.1f})")

    if brightness < min_brightness:
        reasons.append(f"too_dark({brightness:.1f}<{min_brightness:.1f})")
    elif brightness > max_brightness:
        reasons.append(f"overexposed({brightness:.1f}>{max_brightness:.1f})")

    landmark_spread_ratio = 1.0
    if landmarks is not None and len(landmarks) >= 2 and w > 0:
        right_eye = landmarks[0]
        left_eye = landmarks[1]
        eye_dist = float(np.linalg.norm(right_eye - left_eye))
        landmark_spread_ratio = eye_dist / float(w)
        if landmark_spread_ratio < min_landmark_ratio:
            reasons.append(
                f"insufficient_visibility(eye_ratio={landmark_spread_ratio:.2f}<{min_landmark_ratio:.2f})"
            )

    # Composite normalized quality score in [0, 1] for ranking enrollment samples.
    size_score = min(1.0, min(w, h) / max(1.0, float(min_size_px * 2.5)))
    blur_norm = min(1.0, blur_score / max(1.0, min_blur_var * 3.0))
    bright_mid = (min_brightness + max_brightness) * 0.5
    bright_half_span = max(1.0, (max_brightness - min_brightness) * 0.5)
    bright_score = max(0.0, 1.0 - abs(brightness - bright_mid) / bright_half_span)
    pose_score = min(1.0, landmark_spread_ratio / 0.40)

    quality_score = float(
        0.30 * size_score + 0.35 * blur_norm + 0.15 * bright_score + 0.20 * pose_score
    )

    return FaceQualityResult(
        passed=len(reasons) == 0,
        blur_score=blur_score,
        brightness=brightness,
        face_width=w,
        face_height=h,
        landmark_spread_ratio=landmark_spread_ratio,
        quality_score=quality_score,
        reasons=reasons,
    )
