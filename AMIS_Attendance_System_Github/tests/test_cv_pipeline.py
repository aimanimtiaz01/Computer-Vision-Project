"""Unit and integration tests for CV preprocessing, quality, matching, tracking, and models."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from modules.evaluation import compute_classification_metrics, split_held_out_gallery_and_probe
from modules.face_detection import YuNetFaceDetector
from modules.face_quality import assess_face_quality
from modules.face_recognition import FaceMatcher, SFaceRecognizer, cosine_similarity
from modules.preprocessing import apply_clahe_bgr, bgr_to_rgb, crop_face_with_padding, resize_frame
from modules.tracking import MultiFaceTracker, TrackObservation


def _norm_vec(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_preprocessing_operations() -> None:
    img = np.full((600, 1600, 3), 100, dtype=np.uint8)
    resized = resize_frame(img, max_width=800)
    assert resized.shape == (300, 800, 3)

    # Narrower images should not be upscaled
    small = np.full((120, 200, 3), 80, dtype=np.uint8)
    assert resize_frame(small, max_width=800).shape == (120, 200, 3)

    enhanced = apply_clahe_bgr(resized)
    assert enhanced.shape == resized.shape

    rgb = bgr_to_rgb(resized)
    assert rgb.shape == resized.shape

    crop = crop_face_with_padding(resized, (10, 10, 80, 80), padding_ratio=0.25)
    assert crop.shape[0] > 80 and crop.shape[1] > 80


def test_face_quality_filtering() -> None:
    # Sharp high-contrast pattern passes
    sharp = np.zeros((300, 300, 3), dtype=np.uint8)
    cv2.rectangle(sharp, (60, 60), (220, 220), (140, 140, 140), -1)
    for k in range(70, 210, 12):
        cv2.line(sharp, (k, 70), (k, 210), (220, 220, 220), 2)
    landmarks_ok = np.array(
        [[110, 120], [170, 120], [140, 150], [115, 180], [165, 180]], dtype=np.float32
    )
    res_ok = assess_face_quality(sharp, (60, 60, 160, 160), landmarks=landmarks_ok)
    assert res_ok.passed is True

    # Tiny face rejected
    res_small = assess_face_quality(sharp, (60, 60, 20, 20), min_size_px=40)
    assert res_small.passed is False
    assert any(r.startswith("too_small") for r in res_small.reasons)

    # Uniform blurry face rejected
    flat = np.full((300, 300, 3), 120, dtype=np.uint8)
    res_blur = assess_face_quality(flat, (50, 50, 120, 120))
    assert res_blur.passed is False
    assert any(r.startswith("blurry") for r in res_blur.reasons)


def test_cosine_matcher_and_unknown_rejection() -> None:
    matcher = FaceMatcher()
    v_amna = _norm_vec(10)
    v_saim = _norm_vec(20)
    v_unknown = _norm_vec(99)

    matcher.add_student_embedding("S-001", "Amna", v_amna)
    matcher.add_student_embedding("S-003", "Saim", v_saim)

    assert cosine_similarity(v_amna, v_amna) == pytest.approx(1.0, abs=1e-4)

    # Slight perturbation of Amna matches Amna
    noisy_amna = v_amna + 0.05 * _norm_vec(11)
    noisy_amna /= np.linalg.norm(noisy_amna)
    m_known = matcher.match(noisy_amna, threshold=0.38)
    assert m_known.is_known is True
    assert m_known.student_id == "S-001"

    # Unrelated embedding returns UNKNOWN (never forced)
    m_unk = matcher.match(v_unknown, threshold=0.38)
    assert m_unk.is_known is False
    assert m_unk.student_id == "UNKNOWN"


def test_kalman_hungarian_tracker_multi_frame_voting() -> None:
    tracker = MultiFaceTracker(min_votes=3, min_vote_ratio=0.60)

    # Frame 1: one-frame hit must NOT confirm identity immediately
    st1 = tracker.update([((100, 100, 80, 80), TrackObservation("S-001", "Amna", 0.72, True))])
    assert len(st1) == 1
    assert st1[0].confirmed is False

    # Frame 2 & 3: consistent observations across moving box confirm track
    tracker.update([((104, 102, 80, 80), TrackObservation("S-001", "Amna", 0.74, True))])
    st3 = tracker.update([((108, 104, 80, 80), TrackObservation("S-001", "Amna", 0.75, True))])
    assert st3[0].confirmed is True
    assert st3[0].student_id == "S-001"
    assert st3[0].vote_count == 3

    # Multi-face tracking: add a second unknown person in parallel
    st4 = tracker.update(
        [
            ((112, 106, 80, 80), TrackObservation("S-001", "Amna", 0.71, True)),
            ((350, 120, 82, 82), TrackObservation("UNKNOWN", "UNKNOWN", 0.14, False)),
        ]
    )
    assert len(st4) == 2
    ids = {s.student_id for s in st4}
    assert ids == {"S-001", "UNKNOWN"}


def test_evaluation_helpers() -> None:
    folders = {
        "S-001": [Path(f"a_{i}.jpg") for i in range(6)],
        "S-002": [Path(f"b_{i}.jpg") for i in range(6)],
    }
    gallery, probes = split_held_out_gallery_and_probe(
        folders, unknown_images=[Path("u_0.jpg"), Path("u_1.jpg")], probe_ratio=0.33
    )
    assert len(gallery["S-001"]) == 4
    assert len(probes) == 6  # 2 per student + 2 unknown

    acc, mp, mr, mf1, _ = compute_classification_metrics(
        ["S-001", "S-002", "UNKNOWN"], ["S-001", "S-002", "UNKNOWN"]
    )
    assert acc == 1.0 and mp == 1.0 and mr == 1.0 and mf1 == 1.0


@pytest.mark.skipif(
    not config.YUNET_MODEL_PATH.exists() or not config.SFACE_MODEL_PATH.exists(),
    reason="YuNet/SFace ONNX model files not present locally.",
)
def test_real_yunet_and_sface_models_load_and_run() -> None:
    detector = YuNetFaceDetector(config.YUNET_MODEL_PATH)
    recognizer = SFaceRecognizer(config.SFACE_MODEL_PATH)
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    assert detector.detect(blank) == []
    fake_aligned = np.full((112, 112, 3), 127, dtype=np.uint8)
    emb = recognizer.extract_embedding(fake_aligned)
    assert emb.shape == (128,)
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-3)
