"""OpenCV preprocessing utilities for classroom and enrollment imagery.

Operations are intentionally kept non-destructive to facial identity geometry
and color balance so downstream landmark detection and deep embeddings remain accurate.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

import config


def resize_frame(
    image: np.ndarray,
    max_width: int = config.DEFAULT_MAX_FRAME_WIDTH,
) -> np.ndarray:
    """Resize an image down to `max_width` while preserving aspect ratio.

    Images narrower than `max_width` are returned unchanged so facial details
    on small inputs are not degraded by unnecessary upsampling.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    height, width = image.shape[:2]
    if max_width <= 0 or width <= max_width:
        return image

    scale = max_width / float(width)
    new_height = max(1, int(round(height * scale)))
    # INTER_AREA produces minimal aliasing when downsampling video frames.
    return cv2.resize(image, (max_width, new_height), interpolation=cv2.INTER_AREA)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to RGB for Streamlit/PIL rendering."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image (e.g., from PIL/Streamlit uploader) to OpenCV BGR."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def apply_clahe_bgr(
    image: np.ndarray,
    clip_limit: float = config.CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = config.CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """Enhance uneven illumination using CLAHE on the LAB luminance channel only.

    Applying CLAHE exclusively to the L channel improves contrast in shadowed or
    backlit classroom environments without distorting skin-tone chromaticity
    in the A/B channels.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    if image.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(image)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def crop_face_with_padding(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    padding_ratio: float = config.ENROLLMENT_CROP_PADDING_RATIO,
) -> np.ndarray:
    """Crop a face bounding box `(x, y, w, h)` with safe boundary clipping."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    img_h, img_w = image.shape[:2]
    x, y, w, h = bbox
    pad_w = int(round(w * padding_ratio))
    pad_h = int(round(h * padding_ratio))

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(img_w, x + w + pad_w)
    y2 = min(img_h, y + h + pad_h)

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid crop bounds for bbox {bbox} on image {(img_w, img_h)}.")

    return image[y1:y2, x1:x2].copy()


def preprocess_frame(
    image: np.ndarray,
    max_width: int = config.DEFAULT_MAX_FRAME_WIDTH,
    use_clahe: bool = True,
) -> np.ndarray:
    """Standard preprocessing pipeline: resize then optional LAB-CLAHE enhancement."""
    resized = resize_frame(image, max_width=max_width)
    if use_clahe:
        return apply_clahe_bgr(resized)
    return resized
