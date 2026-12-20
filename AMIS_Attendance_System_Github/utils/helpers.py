"""Shared utility functions for model management, drawing overlays, and sanitization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

import config


@dataclass
class AnnotationItem:
    """Visual overlay specification for one detected/tracked face."""

    bbox: Tuple[int, int, int, int]
    label: str
    similarity: float = 0.0
    is_known: bool = False
    confirmed: bool = False
    quality_passed: bool = True
    track_id: Optional[int] = None
    rejection_reasons: Optional[List[str]] = None


def sanitize_identifier(value: str) -> str:
    """Convert an arbitrary ID/name into a filesystem-safe token."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._-") or "item"


def download_file(url: str, destination: Path, timeout_sec: int = 120) -> None:
    """Download a model file atomically with Content-Length verification."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".part")
    headers = {"User-Agent": "AMIS-Attendance-Module/1.0"}

    with requests.get(url, headers=headers, stream=True, timeout=timeout_sec) as resp:
        resp.raise_for_status()
        expected_len = resp.headers.get("Content-Length")
        with open(temp_path, "wb") as out:
            for chunk in resp.iter_content(chunk_size=131072):
                if chunk:
                    out.write(chunk)

    actual_size = temp_path.stat().st_size
    if actual_size == 0:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file from '{url}' is empty.")

    if expected_len is not None and expected_len.isdigit():
        if actual_size != int(expected_len):
            temp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Incomplete download for '{destination.name}': "
                f"expected {expected_len} bytes, got {actual_size} bytes."
            )

    temp_path.replace(destination)


def _is_valid_onnx_file(path: Path) -> bool:
    """Quick structural validation that an ONNX file exists and parses cleanly."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        import onnxruntime as ort

        ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return True
    except Exception:
        return False


def ensure_models_available() -> Dict[str, Tuple[bool, str]]:
    """Verify YuNet and SFace ONNX model files exist and parse cleanly, downloading if needed."""
    targets = [
        ("YuNet", config.YUNET_MODEL_PATH, config.YUNET_MODEL_URL),
        ("SFace", config.SFACE_MODEL_PATH, config.SFACE_MODEL_URL),
    ]
    status: Dict[str, Tuple[bool, str]] = {}
    for name, path, url in targets:
        if _is_valid_onnx_file(path):
            status[name] = (True, f"Ready ({path.name})")
            continue
        if path.exists():
            path.unlink(missing_ok=True)
        try:
            download_file(url, path)
            if not _is_valid_onnx_file(path):
                path.unlink(missing_ok=True)
                raise RuntimeError("Downloaded ONNX file failed protobuf/InferenceSession validation.")
            status[name] = (True, f"Downloaded ({path.name})")
        except Exception as exc:
            status[name] = (
                False,
                f"Failed to download {name} from {url}: {exc}. "
                f"Download manually and place at {path}.",
            )
    return status


def draw_face_annotations(
    image: np.ndarray,
    items: List[AnnotationItem],
) -> np.ndarray:
    """Render clean academic-theme bounding boxes and confidence labels on a BGR copy."""
    canvas = image.copy()
    for item in items:
        x, y, w, h = item.bbox
        if not item.quality_passed:
            color = (140, 140, 140)  # Slate gray: quality rejected
            reason = ", ".join(item.rejection_reasons or ["low_quality"])
            text = f"SKIPPED ({reason})"
        elif item.is_known and item.confirmed:
            color = (128, 160, 0)  # Teal-green in BGR
            prefix = f"[T{item.track_id}] " if item.track_id is not None else ""
            text = f"{prefix}{item.label} ({item.similarity:.2f})"
        elif item.is_known:
            color = (0, 165, 255)  # Amber: voting/confirming
            prefix = f"[T{item.track_id}] " if item.track_id is not None else ""
            text = f"{prefix}{item.label}? ({item.similarity:.2f})"
        else:
            color = (60, 60, 220)  # Red in BGR: UNKNOWN
            prefix = f"[T{item.track_id}] " if item.track_id is not None else ""
            text = f"{prefix}UNKNOWN ({item.similarity:.2f})"

        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.52
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        label_y = max(y - 8, th + 8)
        cv2.rectangle(
            canvas,
            (x, label_y - th - 6),
            (x + tw + 8, label_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            text,
            (x + 4, label_y - 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return canvas


def decode_uploaded_image(file_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR ndarray."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode uploaded image file.")
    return img
