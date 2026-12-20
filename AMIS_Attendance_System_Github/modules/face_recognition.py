"""Modular facial alignment, embedding extraction, and cosine similarity matching.

Uses OpenCV Zoo SFace (`face_recognition_sface_2021dec.onnx`) by default.
SFace results are always explicitly labeled as SFace (never mislabeled as ArcFace).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from modules.face_detection import DetectedFace


@dataclass
class RecognitionMatch:
    """Identity matching output for a single face embedding."""

    student_id: str
    student_name: str
    similarity: float
    is_known: bool
    model_name: str


class BaseFaceRecognizer(ABC):
    """Abstract interface for face alignment and embedding extraction."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the pretrained recognition model."""

    @abstractmethod
    def align_face(self, image: np.ndarray, detected_face: DetectedFace) -> np.ndarray:
        """Return an aligned canonical face crop."""

    @abstractmethod
    def extract_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
        """Extract an L2-normalized 1D float32 facial feature embedding."""

    def align_and_extract(
        self, image: np.ndarray, detected_face: DetectedFace
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convenience wrapper returning `(aligned_face, embedding)`."""
        aligned = self.align_face(image, detected_face)
        embedding = self.extract_embedding(aligned)
        return aligned, embedding


class SFaceRecognizer(BaseFaceRecognizer):
    """Pretrained OpenCV Zoo SFace (`face_recognition_sface_2021dec.onnx`) recognizer."""

    def __init__(self, model_path: Path | str = config.SFACE_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"SFace model file not found at '{self.model_path}'. "
                "Run setup.bat or download the official OpenCV Zoo SFace ONNX file."
            )

        self._recognizer = cv2.FaceRecognizerSF_create(
            model=str(self.model_path),
            config="",
        )

    @property
    def model_name(self) -> str:
        return config.RECOGNITION_MODEL_NAME

    @staticmethod
    def _build_detection_row(detected_face: DetectedFace) -> Optional[np.ndarray]:
        if detected_face.raw_detection is not None and len(detected_face.raw_detection) >= 15:
            return detected_face.raw_detection.astype(np.float32)

        if detected_face.landmarks is not None and detected_face.landmarks.shape == (5, 2):
            row = np.zeros(15, dtype=np.float32)
            row[0:4] = np.array(detected_face.bbox, dtype=np.float32)
            row[4:14] = detected_face.landmarks.reshape(-1).astype(np.float32)
            row[14] = float(detected_face.confidence)
            return row
        return None

    def align_face(self, image: np.ndarray, detected_face: DetectedFace) -> np.ndarray:
        """Align face to SFace canonical 112x112 frame using 5-point similarity transform."""
        row = self._build_detection_row(detected_face)
        if row is not None:
            return self._recognizer.alignCrop(image, row)

        # Fallback if landmarks were not supplied by a custom detector
        x, y, w, h = detected_face.bbox
        img_h, img_w = image.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(img_w, x + w), min(img_h, y + h)
        crop = image[y1:y2, x1:x2]
        return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)

    def extract_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
        """Compute L2-normalized 128-D SFace embedding."""
        feat = self._recognizer.feature(aligned_face)
        vec = feat.reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return vec


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Compute cosine similarity in [-1, 1] between two feature embeddings."""
    a = np.asarray(emb1, dtype=np.float32).reshape(-1)
    b = np.asarray(emb2, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


class FaceMatcher:
    """Incremental cosine-similarity gallery matcher with explicit UNKNOWN rejection."""

    def __init__(
        self,
        model_name: str = config.RECOGNITION_MODEL_NAME,
    ) -> None:
        self.model_name = model_name
        # student_id -> (student_name, list of L2-normalized embeddings)
        self._gallery: Dict[str, Tuple[str, List[np.ndarray]]] = {}

    @property
    def enrolled_student_count(self) -> int:
        return len(self._gallery)

    def clear(self) -> None:
        self._gallery.clear()

    def load_gallery(
        self,
        records: List[Tuple[str, str, np.ndarray]],
    ) -> None:
        """Load `(student_id, student_name, embedding)` tuples into the matcher."""
        self._gallery.clear()
        for student_id, student_name, embedding in records:
            self.add_student_embedding(student_id, student_name, embedding)

    def add_student_embedding(
        self,
        student_id: str,
        student_name: str,
        embedding: np.ndarray,
    ) -> None:
        """Incrementally register a single embedding without rebuilding other students."""
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm

        if student_id not in self._gallery:
            self._gallery[student_id] = (student_name, [vec])
        else:
            _, existing = self._gallery[student_id]
            existing.append(vec)
            # Keep student_name synced if updated
            self._gallery[student_id] = (student_name, existing)

    def remove_student(self, student_id: str) -> None:
        """Remove a student (e.g., when deactivated) without rebuilding others."""
        self._gallery.pop(student_id, None)

    def match(
        self,
        query_embedding: np.ndarray,
        threshold: float = config.RECOGNITION_COSINE_THRESHOLD,
    ) -> RecognitionMatch:
        """Match query embedding against enrolled active students via cosine similarity.

        Never forces a match: if the best similarity falls below `threshold`,
        returns `student_id="UNKNOWN"`, `is_known=False`.
        """
        if not self._gallery:
            return RecognitionMatch(
                student_id=config.UNKNOWN_LABEL,
                student_name=config.UNKNOWN_LABEL,
                similarity=0.0,
                is_known=False,
                model_name=self.model_name,
            )

        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-12:
            q = q / q_norm

        best_id = config.UNKNOWN_LABEL
        best_name = config.UNKNOWN_LABEL
        best_sim = -1.0

        for student_id, (student_name, embeddings) in self._gallery.items():
            if not embeddings:
                continue
            mat = np.vstack(embeddings)
            sims = mat @ q
            student_best = float(np.max(sims))
            if student_best > best_sim:
                best_sim = student_best
                best_id = student_id
                best_name = student_name

        clamped_sim = max(0.0, best_sim)
        if best_sim >= threshold:
            return RecognitionMatch(
                student_id=best_id,
                student_name=best_name,
                similarity=clamped_sim,
                is_known=True,
                model_name=self.model_name,
            )

        return RecognitionMatch(
            student_id=config.UNKNOWN_LABEL,
            student_name=config.UNKNOWN_LABEL,
            similarity=clamped_sim,
            is_known=False,
            model_name=self.model_name,
        )
