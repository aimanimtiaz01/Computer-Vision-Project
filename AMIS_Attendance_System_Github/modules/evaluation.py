"""Separate evaluation module for face detection, recognition, unknown rejection, and speed.

Provides real measurable evaluation metrics (never fabricated):
  - Detection rate
  - Recognition accuracy, macro Precision, macro Recall, macro F1-score
  - Unknown rejection rate (true negative rate on UNKNOWN samples) & False Acceptance Rate
  - Latency (ms/image) and throughput (FPS)
  - Held-out frame splitting for enrollment image folders so evaluation avoids
    testing strictly on identical reference frames.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import config
from modules.face_detection import BaseFaceDetector
from modules.face_quality import assess_face_quality
from modules.face_recognition import BaseFaceRecognizer, FaceMatcher
from modules.preprocessing import apply_clahe_bgr, resize_frame


@dataclass
class LabeledSample:
    """Single labeled image path for biometric evaluation."""

    image_path: Path
    true_label: str  # student_id or "UNKNOWN"


@dataclass
class EvaluationMetrics:
    """Measured classification and runtime performance metrics."""

    total_samples: int
    detected_faces: int
    detection_rate: float
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    unknown_total: int
    unknown_rejected: int
    unknown_rejection_rate: Optional[float]
    false_acceptance_rate: Optional[float]
    avg_latency_ms: float
    fps: float
    per_class_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    notes: str = ""


def split_held_out_gallery_and_probe(
    student_image_folders: Dict[str, List[Path]],
    unknown_images: Optional[List[Path]] = None,
    probe_ratio: float = 0.30,
) -> Tuple[Dict[str, List[Path]], List[LabeledSample]]:
    """Split each student's extracted samples into enrollment gallery vs held-out probes.

    Ensures evaluation probes are held-out frames rather than the exact reference
    images stored in the matcher gallery.
    """
    gallery: Dict[str, List[Path]] = {}
    probes: List[LabeledSample] = []

    for student_id, paths in student_image_folders.items():
        ordered = sorted(paths)
        if len(ordered) <= 1:
            gallery[student_id] = ordered
            continue

        n_probe = max(1, int(round(len(ordered) * probe_ratio)))
        n_probe = min(n_probe, len(ordered) - 1)
        # Uniform stride selection so held-out frames cover multiple angles/timestamps
        probe_indices = set(np.linspace(0, len(ordered) - 1, num=n_probe, dtype=int).tolist())
        gallery[student_id] = [p for idx, p in enumerate(ordered) if idx not in probe_indices]
        for idx in sorted(probe_indices):
            probes.append(LabeledSample(image_path=ordered[idx], true_label=student_id))

    if unknown_images:
        for p in sorted(unknown_images):
            probes.append(LabeledSample(image_path=p, true_label=config.UNKNOWN_LABEL))

    return gallery, probes


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> Tuple[float, float, float, float, Dict[str, Dict[str, float]]]:
    """Compute accuracy, macro precision/recall/F1, and per-class stats."""
    if not y_true:
        return 0.0, 0.0, 0.0, 0.0, {}

    labels = sorted(set(y_true) | set(y_pred))
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / float(len(y_true))

    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    per_class: Dict[str, Dict[str, float]] = {}

    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)

        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        support = sum(1 for t in y_true if t == lbl)
        if support > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": float(support),
        }

    macro_p = float(np.mean(precisions)) if precisions else 0.0
    macro_r = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return accuracy, macro_p, macro_r, macro_f1, per_class


def evaluate_recognition_pipeline(
    detector: BaseFaceDetector,
    recognizer: BaseFaceRecognizer,
    matcher: FaceMatcher,
    probe_samples: List[LabeledSample],
    similarity_threshold: float = config.RECOGNITION_COSINE_THRESHOLD,
    use_clahe: bool = True,
) -> EvaluationMetrics:
    """Evaluate detector + recognizer + matcher on labeled probe images."""
    if not probe_samples:
        return EvaluationMetrics(
            total_samples=0,
            detected_faces=0,
            detection_rate=0.0,
            accuracy=0.0,
            macro_precision=0.0,
            macro_recall=0.0,
            macro_f1=0.0,
            unknown_total=0,
            unknown_rejected=0,
            unknown_rejection_rate=None,
            false_acceptance_rate=None,
            avg_latency_ms=0.0,
            fps=0.0,
            notes="No probe samples provided.",
        )

    y_true: List[str] = []
    y_pred: List[str] = []
    detected_count = 0
    total_time_sec = 0.0

    for sample in probe_samples:
        img = cv2.imread(str(sample.image_path))
        if img is None:
            continue

        t0 = time.perf_counter()
        resized = resize_frame(img, max_width=config.DEFAULT_MAX_FRAME_WIDTH)
        proc = apply_clahe_bgr(resized) if use_clahe else resized
        dets = detector.detect(proc)

        pred_label = config.UNKNOWN_LABEL
        if dets:
            detected_count += 1
            best_det = dets[0]
            qual = assess_face_quality(proc, best_det.bbox, landmarks=best_det.landmarks)
            if qual.passed:
                _, emb = recognizer.align_and_extract(proc, best_det)
                match = matcher.match(emb, threshold=similarity_threshold)
                pred_label = match.student_id

        total_time_sec += time.perf_counter() - t0
        y_true.append(sample.true_label)
        y_pred.append(pred_label)

    n = len(y_true)
    if n == 0:
        return EvaluationMetrics(
            total_samples=0,
            detected_faces=0,
            detection_rate=0.0,
            accuracy=0.0,
            macro_precision=0.0,
            macro_recall=0.0,
            macro_f1=0.0,
            unknown_total=0,
            unknown_rejected=0,
            unknown_rejection_rate=None,
            false_acceptance_rate=None,
            avg_latency_ms=0.0,
            fps=0.0,
            notes="All probe image paths failed to load.",
        )

    acc, mp, mr, mf1, per_class = compute_classification_metrics(y_true, y_pred)

    unk_total = sum(1 for t in y_true if t == config.UNKNOWN_LABEL)
    unk_rejected = sum(
        1 for t, p in zip(y_true, y_pred) if t == config.UNKNOWN_LABEL and p == config.UNKNOWN_LABEL
    )
    unk_rate = (unk_rejected / float(unk_total)) if unk_total > 0 else None
    far = ((unk_total - unk_rejected) / float(unk_total)) if unk_total > 0 else None

    avg_ms = (total_time_sec / float(n)) * 1000.0
    fps = (n / total_time_sec) if total_time_sec > 0 else 0.0

    return EvaluationMetrics(
        total_samples=n,
        detected_faces=detected_count,
        detection_rate=round(detected_count / float(n), 4),
        accuracy=round(acc, 4),
        macro_precision=round(mp, 4),
        macro_recall=round(mr, 4),
        macro_f1=round(mf1, 4),
        unknown_total=unk_total,
        unknown_rejected=unk_rejected,
        unknown_rejection_rate=round(unk_rate, 4) if unk_rate is not None else None,
        false_acceptance_rate=round(far, 4) if far is not None else None,
        avg_latency_ms=round(avg_ms, 2),
        fps=round(fps, 2),
        per_class_stats=per_class,
        notes=(
            f"Evaluated {n} probe samples using {detector.model_name} + "
            f"{recognizer.model_name} (cosine threshold={similarity_threshold:.2f})."
        ),
    )
