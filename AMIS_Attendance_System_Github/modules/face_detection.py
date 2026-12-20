"""Modular face detection module backed by OpenCV Zoo YuNet."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config


@dataclass
class DetectedFace:
    """Single detected face bounding box, confidence, and optional 5-point landmarks."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    landmarks: Optional[np.ndarray] = None  # shape (5, 2)
    raw_detection: Optional[np.ndarray] = None  # 15-element YuNet row for alignCrop

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        x, y, w, h = self.bbox
        return (x, y, x + w, y + h)


class BaseFaceDetector(ABC):
    """Abstract interface so detection models can be swapped independently."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable identifier of the active face detection model."""

    @abstractmethod
    def detect(self, image: np.ndarray) -> List[DetectedFace]:
        """Detect faces in an OpenCV BGR image."""


class YuNetFaceDetector(BaseFaceDetector):
    """Pretrained OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`) detector."""

    def __init__(
        self,
        model_path: Path | str = config.YUNET_MODEL_PATH,
        score_threshold: float = config.MIN_DETECTION_CONFIDENCE,
        nms_threshold: float = config.DETECTION_NMS_THRESHOLD,
        top_k: int = config.DETECTION_TOP_K,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YuNet model file not found at '{self.model_path}'. "
                "Run setup.bat or download the official OpenCV Zoo YuNet ONNX file."
            )

        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)

        self._detector = cv2.FaceDetectorYN_create(
            model=str(self.model_path),
            config="",
            input_size=(320, 320),
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            top_k=self.top_k,
        )

    @property
    def model_name(self) -> str:
        return config.DETECTION_MODEL_NAME

    def detect(self, image: np.ndarray) -> List[DetectedFace]:
        """Detect faces and 5-point landmarks in a BGR frame."""
        if image is None or image.size == 0:
            return []

        img_h, img_w = image.shape[:2]
        self._detector.setInputSize((img_w, img_h))
        _, raw_faces = self._detector.detect(image)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: List[DetectedFace] = []
        for row in raw_faces:
            x, y, w, h = [int(round(v)) for v in row[:4]]
            # Clamp bounding box inside frame boundaries
            x_clamped = max(0, x)
            y_clamped = max(0, y)
            w_clamped = min(img_w - x_clamped, w - max(0, -x))
            h_clamped = min(img_h - y_clamped, h - max(0, -y))
            if w_clamped <= 0 or h_clamped <= 0:
                continue

            landmarks = row[4:14].reshape(5, 2).astype(np.float32)
            confidence = float(row[14])

            results.append(
                DetectedFace(
                    bbox=(x_clamped, y_clamped, w_clamped, h_clamped),
                    confidence=confidence,
                    landmarks=landmarks,
                    raw_detection=row.astype(np.float32),
                )
            )

        results.sort(key=lambda d: d.bbox[2] * d.bbox[3], reverse=True)
        return results
