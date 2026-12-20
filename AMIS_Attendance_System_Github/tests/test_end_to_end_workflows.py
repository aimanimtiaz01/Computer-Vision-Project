"""End-to-end workflow and Streamlit UI smoke tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import config
from modules.database import DatabaseManager
from modules.evaluation import LabeledSample, evaluate_recognition_pipeline
from modules.face_detection import BaseFaceDetector, DetectedFace, YuNetFaceDetector
from modules.face_recognition import BaseFaceRecognizer, FaceMatcher, SFaceRecognizer
from modules.tracking import MultiFaceTracker
from modules.video_processing import ClassroomRecognitionPipeline, EnrollmentVideoProcessor


def _write_synthetic_video(path: Path, num_frames: int = 15, size: tuple[int, int] = (320, 240)) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, size)
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            frame = np.full((size[1], size[0], 3), 120 + (idx % 10) * 3, dtype=np.uint8)
            cv2.circle(frame, (160, 120), 40, (200, 180, 160), -1)
            writer.write(frame)
    finally:
        writer.release()


@pytest.mark.skipif(
    not config.YUNET_MODEL_PATH.exists() or not config.SFACE_MODEL_PATH.exists(),
    reason="YuNet/SFace ONNX model files not present locally.",
)
def test_video_workflows_and_evaluation_run_without_error(tmp_path: Path) -> None:
    vid_path = tmp_path / "sample_video.mp4"
    _write_synthetic_video(vid_path)

    detector = YuNetFaceDetector(config.YUNET_MODEL_PATH)
    recognizer = SFaceRecognizer(config.SFACE_MODEL_PATH)
    matcher = FaceMatcher(recognizer.model_name)

    enroll_proc = EnrollmentVideoProcessor(detector=detector, recognizer=recognizer)
    enroll_report = enroll_proc.extract_samples(
        video_path=vid_path,
        student_id="S-TEST",
        output_root=tmp_path / "faces",
        sample_interval_sec=0.2,
        max_samples=5,
    )
    assert enroll_report.frames_sampled >= 1

    cls_pipe = ClassroomRecognitionPipeline(
        detector=detector,
        recognizer=recognizer,
        matcher=matcher,
    )
    progress_values: list[int] = []
    vid_summary = cls_pipe.process_video_with_tracking(
        video_path=vid_path,
        tracker=MultiFaceTracker(),
        frame_stride=2,
        on_progress=lambda read, total: progress_values.append(
            min(99, max(0, int(round((read / float(total)) * 100)))) if total > 0 else 0
        ),
    )
    assert vid_summary.frames_processed >= 1
    assert vid_summary.effective_fps > 0.0
    assert progress_values == sorted(progress_values)

    # Empty/no-face evaluation gracefully returns structured EvaluationMetrics
    eval_metrics = evaluate_recognition_pipeline(
        detector=detector,
        recognizer=recognizer,
        matcher=matcher,
        probe_samples=[],
    )
    assert eval_metrics.total_samples == 0


def test_evaluation_enforces_quality_policy(tmp_path: Path) -> None:
    """Faces failing assess_face_quality must not be recognized even if width >= 24."""
    blurry_img_path = tmp_path / "blurry.jpg"
    cv2.imwrite(str(blurry_img_path), np.full((200, 200, 3), 120, dtype=np.uint8))

    class _StubDetector(BaseFaceDetector):
        @property
        def model_name(self) -> str:
            return "StubDetector"

        def detect(self, image: np.ndarray) -> list[DetectedFace]:
            return [DetectedFace(bbox=(40, 40, 80, 80), confidence=0.95)]

    class _FailIfCalledRecognizer(BaseFaceRecognizer):
        @property
        def model_name(self) -> str:
            return "StubRecognizer"

        def align_face(self, image: np.ndarray, detected_face: DetectedFace) -> np.ndarray:
            raise AssertionError("Quality-rejected face should not reach align_face")

        def extract_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
            raise AssertionError("Quality-rejected face should not reach extract_embedding")

    matcher = FaceMatcher("StubRecognizer")
    matcher.add_student_embedding("S-001", "Amna", np.ones(128, dtype=np.float32) / np.sqrt(128))

    metrics = evaluate_recognition_pipeline(
        detector=_StubDetector(),
        recognizer=_FailIfCalledRecognizer(),
        matcher=matcher,
        probe_samples=[LabeledSample(image_path=blurry_img_path, true_label="S-001")],
    )
    assert metrics.total_samples == 1
    assert metrics.detected_faces == 1
    assert metrics.accuracy == 0.0


def test_video_progress_never_wraps_on_longer_video(tmp_path: Path) -> None:
    """Progress callback remains monotonic even beyond 40+ processed frames."""
    long_vid = tmp_path / "long_video.mp4"
    _write_synthetic_video(long_vid, num_frames=50)

    class _NoFaceDetector(BaseFaceDetector):
        @property
        def model_name(self) -> str:
            return "NoFace"

        def detect(self, image: np.ndarray) -> list[DetectedFace]:
            return []

    class _DummyRecognizer(BaseFaceRecognizer):
        @property
        def model_name(self) -> str:
            return "Dummy"

        def align_face(self, image: np.ndarray, detected_face: DetectedFace) -> np.ndarray:
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def extract_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
            return np.zeros(128, dtype=np.float32)

    pipe = ClassroomRecognitionPipeline(
        detector=_NoFaceDetector(),
        recognizer=_DummyRecognizer(),
        matcher=FaceMatcher("Dummy"),
    )
    seen_pcts: list[int] = []
    summary = pipe.process_video_with_tracking(
        video_path=long_vid,
        tracker=MultiFaceTracker(),
        frame_stride=1,
        on_progress=lambda read, total: seen_pcts.append(
            min(99, max(0, int(round((read / float(total)) * 100)))) if total > 0 else 0
        ),
    )
    assert summary.frames_processed == 50
    assert len(seen_pcts) == 50
    assert seen_pcts == sorted(seen_pcts)
    assert seen_pcts[-1] == 99


def test_streamlit_app_renders_all_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate database path for UI smoke test
    test_db_path = tmp_path / "ui_test.db"
    monkeypatch.setattr(config, "DATABASE_PATH", test_db_path)

    # Clear cached resource if previously populated
    import app as amis_app

    amis_app.get_database.clear()
    amis_app.load_cv_models.clear()

    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception

    # Navigate through all 7 sidebar pages and confirm zero exceptions
    pages = [
        "Dashboard",
        "Student Registration",
        "Face Recognition",
        "Attendance Session",
        "Attendance Records",
        "Reports & Analytics",
        "Evaluation & Diagnostics",
    ]
    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception while rendering page '{page_name}': {at.exception}"
