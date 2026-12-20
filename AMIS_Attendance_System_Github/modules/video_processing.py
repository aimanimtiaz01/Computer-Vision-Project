"""Video processing workflows for:
  A. Individual Student Enrollment Video Frame Extraction
  B. Classroom Attendance Video / Image Processing with Multi-Frame Tracking
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from modules.face_detection import BaseFaceDetector, DetectedFace
from modules.face_quality import FaceQualityResult, assess_face_quality
from modules.face_recognition import BaseFaceRecognizer, FaceMatcher, RecognitionMatch
from modules.preprocessing import apply_clahe_bgr, crop_face_with_padding, resize_frame
from modules.tracking import MultiFaceTracker, TrackIdentityStatus, TrackObservation
from utils.helpers import AnnotationItem, draw_face_annotations, sanitize_identifier


@dataclass
class ExtractedSample:
    """One quality-checked, deduplicated face crop extracted from an enrollment video."""

    image_path: Path
    frame_index: int
    timestamp_sec: float
    quality_score: float
    blur_score: float
    face_width: int
    face_height: int
    embedding: Optional[np.ndarray] = None


@dataclass
class EnrollmentExtractionReport:
    """Summary statistics produced by enrollment video processing."""

    student_id: str
    video_path: str
    total_video_frames: int
    fps: float
    frames_sampled: int = 0
    faces_detected: int = 0
    rejected_size: int = 0
    rejected_blur: int = 0
    rejected_lighting: int = 0
    rejected_pose: int = 0
    rejected_duplicate: int = 0
    samples_saved: int = 0
    samples: List[ExtractedSample] = field(default_factory=list)


def _compute_hsv_histogram(bgr_crop: np.ndarray) -> np.ndarray:
    """Compute normalized H-S histogram for fast near-duplicate frame filtering."""
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist


class EnrollmentVideoProcessor:
    """Workflow A: Extract diverse, quality-filtered reference faces from enrollment videos."""

    def __init__(
        self,
        detector: BaseFaceDetector,
        recognizer: Optional[BaseFaceRecognizer] = None,
        use_clahe: bool = True,
        min_face_size_px: int = config.MIN_FACE_SIZE_PX,
        min_blur_var: float = config.MIN_BLUR_LAPLACIAN_VAR,
        dedup_hist_threshold: float = config.ENROLLMENT_DEDUP_HIST_CORR_THRESHOLD,
    ) -> None:
        self.detector = detector
        self.recognizer = recognizer
        self.use_clahe = use_clahe
        self.min_face_size_px = min_face_size_px
        self.min_blur_var = min_blur_var
        self.dedup_hist_threshold = dedup_hist_threshold

    def extract_samples(
        self,
        video_path: Path | str,
        student_id: str,
        output_root: Path = config.FACE_IMAGES_DIR,
        sample_interval_sec: float = config.ENROLLMENT_SAMPLE_INTERVAL_SEC,
        max_samples: int = config.ENROLLMENT_MAX_SAMPLES,
    ) -> EnrollmentExtractionReport:
        """Read an individual enrollment video, filter quality/duplicates, and save face crops."""
        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Enrollment video not found: '{vpath}'")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video stream '{vpath}'.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, int(round(fps * max(0.05, sample_interval_sec))))

        student_dir = output_root / sanitize_identifier(student_id)
        student_dir.mkdir(parents=True, exist_ok=True)

        report = EnrollmentExtractionReport(
            student_id=student_id,
            video_path=str(vpath),
            total_video_frames=total_frames,
            fps=fps,
        )

        accepted_hists: List[np.ndarray] = []
        frame_idx = 0
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        try:
            while report.samples_saved < max_samples:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_idx % stride != 0:
                    frame_idx += 1
                    continue

                report.frames_sampled += 1
                resized = resize_frame(frame, max_width=config.DEFAULT_MAX_FRAME_WIDTH)
                proc = apply_clahe_bgr(resized) if self.use_clahe else resized

                detections = self.detector.detect(proc)
                if not detections:
                    frame_idx += 1
                    continue

                report.faces_detected += len(detections)
                # Enrollment videos capture one individual: select largest/primary face
                primary = detections[0]
                qual = assess_face_quality(
                    proc,
                    primary.bbox,
                    landmarks=primary.landmarks,
                    min_size_px=self.min_face_size_px,
                    min_blur_var=self.min_blur_var,
                )
                if not qual.passed:
                    for reason in qual.reasons:
                        if reason.startswith("too_small"):
                            report.rejected_size += 1
                        elif reason.startswith("blurry"):
                            report.rejected_blur += 1
                        elif reason.startswith("too_dark") or reason.startswith("overexposed"):
                            report.rejected_lighting += 1
                        elif reason.startswith("insufficient_visibility"):
                            report.rejected_pose += 1
                    frame_idx += 1
                    continue

                crop = crop_face_with_padding(
                    resized, primary.bbox, padding_ratio=config.ENROLLMENT_CROP_PADDING_RATIO
                )
                hist = _compute_hsv_histogram(crop)
                is_dup = any(
                    cv2.compareHist(hist, prev_hist, cv2.HISTCMP_CORREL) >= self.dedup_hist_threshold
                    for prev_hist in accepted_hists
                )
                if is_dup:
                    report.rejected_duplicate += 1
                    frame_idx += 1
                    continue

                embedding: Optional[np.ndarray] = None
                if self.recognizer is not None:
                    _, embedding = self.recognizer.align_and_extract(proc, primary)

                accepted_hists.append(hist)
                out_name = f"enroll_{stamp}_f{frame_idx:05d}.jpg"
                out_path = student_dir / out_name
                cv2.imwrite(str(out_path), crop)

                report.samples_saved += 1
                report.samples.append(
                    ExtractedSample(
                        image_path=out_path,
                        frame_index=frame_idx,
                        timestamp_sec=round(frame_idx / fps, 2),
                        quality_score=round(qual.quality_score, 4),
                        blur_score=round(qual.blur_score, 2),
                        face_width=qual.face_width,
                        face_height=qual.face_height,
                        embedding=embedding,
                    )
                )
                frame_idx += 1
        finally:
            cap.release()

        return report


@dataclass
class FaceRecognitionEvent:
    """Per-face output from running detection + quality + recognition on a single image."""

    bbox: Tuple[int, int, int, int]
    detection_confidence: float
    quality: FaceQualityResult
    match: Optional[RecognitionMatch]
    track_status: Optional[TrackIdentityStatus] = None


@dataclass
class FrameProcessingResult:
    """Full pipeline result for a single frame/image."""

    annotated_bgr: np.ndarray
    faces: List[FaceRecognitionEvent]
    processing_ms: float


@dataclass
class VideoAttendanceSummary:
    """Summary of processing a classroom attendance video."""

    video_path: str
    frames_read: int
    frames_processed: int
    total_face_detections: int
    confirmed_identities: Dict[str, Tuple[str, float, str]]  # sid -> (name, conf, timestamp)
    unknown_tracks_observed: int
    elapsed_sec: float
    effective_fps: float
    sample_annotated_frames: List[np.ndarray] = field(default_factory=list)


class ClassroomRecognitionPipeline:
    """Workflow B: Detect, quality-filter, align, embed, match, and track classroom faces."""

    def __init__(
        self,
        detector: BaseFaceDetector,
        recognizer: BaseFaceRecognizer,
        matcher: FaceMatcher,
        use_clahe: bool = True,
        similarity_threshold: float = config.RECOGNITION_COSINE_THRESHOLD,
        min_face_size_px: int = config.MIN_FACE_SIZE_PX,
        min_blur_var: float = config.MIN_BLUR_LAPLACIAN_VAR,
    ) -> None:
        self.detector = detector
        self.recognizer = recognizer
        self.matcher = matcher
        self.use_clahe = use_clahe
        self.similarity_threshold = similarity_threshold
        self.min_face_size_px = min_face_size_px
        self.min_blur_var = min_blur_var

    def process_single_image(
        self,
        bgr_image: np.ndarray,
        max_width: int = config.DEFAULT_MAX_FRAME_WIDTH,
    ) -> FrameProcessingResult:
        """Run full single-frame detection, quality check, alignment, and cosine matching."""
        t0 = time.perf_counter()
        resized = resize_frame(bgr_image, max_width=max_width)
        proc = apply_clahe_bgr(resized) if self.use_clahe else resized

        detections = self.detector.detect(proc)
        events: List[FaceRecognitionEvent] = []
        annotations: List[AnnotationItem] = []

        for det in detections:
            qual = assess_face_quality(
                proc,
                det.bbox,
                landmarks=det.landmarks,
                min_size_px=self.min_face_size_px,
                min_blur_var=self.min_blur_var,
            )
            if not qual.passed:
                events.append(
                    FaceRecognitionEvent(
                        bbox=det.bbox,
                        detection_confidence=det.confidence,
                        quality=qual,
                        match=None,
                    )
                )
                annotations.append(
                    AnnotationItem(
                        bbox=det.bbox,
                        label="SKIPPED",
                        quality_passed=False,
                        rejection_reasons=qual.reasons,
                    )
                )
                continue

            _, embedding = self.recognizer.align_and_extract(proc, det)
            match = self.matcher.match(embedding, threshold=self.similarity_threshold)
            events.append(
                FaceRecognitionEvent(
                    bbox=det.bbox,
                    detection_confidence=det.confidence,
                    quality=qual,
                    match=match,
                )
            )
            annotations.append(
                AnnotationItem(
                    bbox=det.bbox,
                    label=match.student_name if match.is_known else config.UNKNOWN_LABEL,
                    similarity=match.similarity,
                    is_known=match.is_known,
                    confirmed=match.is_known,
                    quality_passed=True,
                )
            )

        annotated = draw_face_annotations(resized, annotations)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FrameProcessingResult(
            annotated_bgr=annotated,
            faces=events,
            processing_ms=round(elapsed_ms, 2),
        )

    def process_video_with_tracking(
        self,
        video_path: Path | str,
        tracker: Optional[MultiFaceTracker] = None,
        frame_stride: int = 3,
        max_frames_to_process: Optional[int] = None,
        on_confirmed: Optional[Callable[[str, str, float, str], None]] = None,
        on_frame_preview: Optional[Callable[[int, np.ndarray, List[TrackIdentityStatus]], None]] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> VideoAttendanceSummary:
        """Process a classroom video with Kalman + IoU + Hungarian tracking and voting."""
        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Classroom video not found: '{vpath}'")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open classroom video '{vpath}'.")

        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        active_tracker = tracker or MultiFaceTracker()
        active_tracker.reset()

        t_start = time.perf_counter()
        frames_read = 0
        frames_processed = 0
        total_face_detections = 0
        confirmed_identities: Dict[str, Tuple[str, float, str]] = {}
        unknown_track_ids = set()
        sample_frames: List[np.ndarray] = []

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames_read += 1

                if (frames_read - 1) % max(1, frame_stride) != 0:
                    continue
                if max_frames_to_process is not None and frames_processed >= max_frames_to_process:
                    break

                frames_processed += 1
                resized = resize_frame(frame, max_width=config.DEFAULT_MAX_FRAME_WIDTH)
                proc = apply_clahe_bgr(resized) if self.use_clahe else resized
                detections = self.detector.detect(proc)
                total_face_detections += len(detections)

                tracker_inputs: List[Tuple[Tuple[int, int, int, int], Optional[TrackObservation]]] = []
                rejected_annotations: List[AnnotationItem] = []

                for det in detections:
                    qual = assess_face_quality(
                        proc,
                        det.bbox,
                        landmarks=det.landmarks,
                        min_size_px=self.min_face_size_px,
                        min_blur_var=self.min_blur_var,
                    )
                    if not qual.passed:
                        rejected_annotations.append(
                            AnnotationItem(
                                bbox=det.bbox,
                                label="SKIPPED",
                                quality_passed=False,
                                rejection_reasons=qual.reasons,
                            )
                        )
                        continue

                    _, emb = self.recognizer.align_and_extract(proc, det)
                    match = self.matcher.match(emb, threshold=self.similarity_threshold)
                    obs = TrackObservation(
                        student_id=match.student_id,
                        student_name=match.student_name,
                        similarity=match.similarity,
                        is_known=match.is_known,
                    )
                    tracker_inputs.append((det.bbox, obs))

                statuses = active_tracker.update(tracker_inputs)
                annotations = list(rejected_annotations)

                for st in statuses:
                    is_known = st.student_id != config.UNKNOWN_LABEL
                    annotations.append(
                        AnnotationItem(
                            bbox=st.bbox,
                            label=st.student_name if is_known else config.UNKNOWN_LABEL,
                            similarity=st.confidence,
                            is_known=is_known,
                            confirmed=st.confirmed,
                            quality_passed=True,
                            track_id=st.track_id,
                        )
                    )
                    if st.confirmed and is_known:
                        if st.student_id not in confirmed_identities:
                            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            confirmed_identities[st.student_id] = (
                                st.student_name,
                                st.confidence,
                                ts,
                            )
                            if on_confirmed is not None:
                                on_confirmed(st.student_id, st.student_name, st.confidence, ts)
                    elif not is_known and st.total_votes >= active_tracker.min_votes:
                        unknown_track_ids.add(st.track_id)

                annotated = draw_face_annotations(resized, annotations)
                if len(sample_frames) < 6 and detections:
                    sample_frames.append(annotated)

                if on_frame_preview is not None:
                    on_frame_preview(frames_processed, annotated, statuses)
                if on_progress is not None:
                    on_progress(frames_read, total_video_frames)
        finally:
            cap.release()

        elapsed = max(1e-6, time.perf_counter() - t_start)
        return VideoAttendanceSummary(
            video_path=str(vpath),
            frames_read=frames_read,
            frames_processed=frames_processed,
            total_face_detections=total_face_detections,
            confirmed_identities=confirmed_identities,
            unknown_tracks_observed=len(unknown_track_ids),
            elapsed_sec=round(elapsed, 3),
            effective_fps=round(frames_processed / elapsed, 2),
            sample_annotated_frames=sample_frames,
        )
