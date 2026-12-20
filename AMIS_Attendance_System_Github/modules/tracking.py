"""Multi-frame face tracking and identity voting module.

Implements face-level multi-object tracking using:
  - 8-state linear Kalman filter (`[cx, cy, w, h, vx, vy, vw, vh]`) for motion prediction
  - Intersection-over-Union (IoU) similarity matrix
  - Hungarian linear assignment (`scipy.optimize.linear_sum_assignment`)
  - Rolling-window majority/weighted identity voting across frames

Note on scope: This implements face-level Kalman + IoU + Hungarian tracking
directly on detected face bounding boxes rather than full-body YOLOv8 + ByteTrack
person tracking. This prevents single-frame misidentifications from immediately
creating attendance entries while remaining lightweight on CPU.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

import config


def bbox_xywh_to_z(bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """Convert `(x, y, w, h)` to Kalman measurement `[cx, cy, w, h]^T`."""
    x, y, w, h = bbox
    return np.array([x + w * 0.5, y + h * 0.5, float(w), float(h)], dtype=np.float64)


def x_to_bbox_xywh(state: np.ndarray) -> Tuple[int, int, int, int]:
    """Convert Kalman state `[cx, cy, w, h, ...]` to integer `(x, y, w, h)`."""
    cx, cy, w, h = state[:4]
    w_clamped = max(1.0, float(w))
    h_clamped = max(1.0, float(h))
    x = int(round(float(cx) - w_clamped * 0.5))
    y = int(round(float(cy) - h_clamped * 0.5))
    return (x, y, int(round(w_clamped)), int(round(h_clamped)))


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two `(x, y, w, h)` boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0, aw) * max(0, ah)
    area_b = max(0, bw) * max(0, bh)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0 else 0.0


def compute_iou_matrix(
    track_boxes: List[Tuple[int, int, int, int]],
    det_boxes: List[Tuple[int, int, int, int]],
) -> np.ndarray:
    """Compute `(len(track_boxes), len(det_boxes))` IoU matrix."""
    if not track_boxes or not det_boxes:
        return np.zeros((len(track_boxes), len(det_boxes)), dtype=np.float64)

    mat = np.zeros((len(track_boxes), len(det_boxes)), dtype=np.float64)
    for i, tb in enumerate(track_boxes):
        for j, db in enumerate(det_boxes):
            mat[i, j] = compute_iou(tb, db)
    return mat


class KalmanFaceBoxFilter:
    """Constant-velocity linear Kalman filter for a 2D bounding box."""

    def __init__(self, initial_bbox: Tuple[int, int, int, int]) -> None:
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = bbox_xywh_to_z(initial_bbox)

        # State transition matrix (dt = 1 frame step)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        # Measurement matrix observes [cx, cy, w, h]
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)

        # State covariance: high uncertainty in initial velocities
        self.P = np.eye(8, dtype=np.float64) * 10.0
        self.P[4:, 4:] *= 100.0

        # Process noise & measurement noise
        self.Q = np.eye(8, dtype=np.float64)
        self.Q[:4, :4] *= 1.0
        self.Q[4:, 4:] *= 0.25

        self.R = np.eye(4, dtype=np.float64) * 4.0

    def predict(self) -> Tuple[int, int, int, int]:
        """Advance state one step and return predicted `(x, y, w, h)`."""
        self.x = self.F @ self.x
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        return x_to_bbox_xywh(self.x)

    def update(self, bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """Update state with an observed `(x, y, w, h)` bounding box."""
        z = bbox_xywh_to_z(bbox)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        return x_to_bbox_xywh(self.x)


@dataclass
class TrackObservation:
    """Single-frame recognition vote attached to a face track."""

    student_id: str
    student_name: str
    similarity: float
    is_known: bool


@dataclass
class TrackIdentityStatus:
    """Aggregated multi-frame identity decision for a tracked face."""

    track_id: int
    bbox: Tuple[int, int, int, int]
    student_id: str
    student_name: str
    confidence: float
    confirmed: bool
    vote_count: int
    total_votes: int


class FaceTrack:
    """Represents one tracked face across consecutive video frames."""

    def __init__(
        self,
        track_id: int,
        initial_bbox: Tuple[int, int, int, int],
        vote_window: int = config.TRACK_VOTE_WINDOW,
    ) -> None:
        self.track_id = track_id
        self.kf = KalmanFaceBoxFilter(initial_bbox)
        self.bbox: Tuple[int, int, int, int] = initial_bbox
        self.hits: int = 1
        self.age: int = 1
        self.time_since_update: int = 0
        self.observations: Deque[TrackObservation] = deque(maxlen=vote_window)

        self.confirmed_student_id: Optional[str] = None
        self.confirmed_student_name: Optional[str] = None
        self.confirmed_confidence: float = 0.0

    def predict(self) -> Tuple[int, int, int, int]:
        self.age += 1
        self.time_since_update += 1
        self.bbox = self.kf.predict()
        return self.bbox

    def update(
        self,
        bbox: Tuple[int, int, int, int],
        observation: Optional[TrackObservation] = None,
    ) -> None:
        self.hits += 1
        self.time_since_update = 0
        self.bbox = self.kf.update(bbox)
        if observation is not None:
            self.observations.append(observation)

    def get_identity_status(
        self,
        min_votes: int = config.TRACK_MIN_VOTES_FOR_CONFIRMATION,
        min_vote_ratio: float = config.TRACK_MIN_VOTE_RATIO,
    ) -> TrackIdentityStatus:
        """Evaluate majority + weighted identity consensus across recent frames."""
        total_votes = len(self.observations)
        if total_votes == 0:
            return TrackIdentityStatus(
                track_id=self.track_id,
                bbox=self.bbox,
                student_id=config.UNKNOWN_LABEL,
                student_name=config.UNKNOWN_LABEL,
                confidence=0.0,
                confirmed=False,
                vote_count=0,
                total_votes=0,
            )

        counts = Counter(obs.student_id for obs in self.observations)
        # Weighted score sums similarities per candidate ID
        weighted_scores: Dict[str, float] = {}
        names: Dict[str, str] = {}
        sims_by_id: Dict[str, List[float]] = {}
        for obs in self.observations:
            weighted_scores[obs.student_id] = (
                weighted_scores.get(obs.student_id, 0.0) + max(0.01, obs.similarity)
            )
            names[obs.student_id] = obs.student_name
            sims_by_id.setdefault(obs.student_id, []).append(obs.similarity)

        # Rank registered candidates by vote count then weighted similarity sum
        known_candidates = [sid for sid in counts if sid != config.UNKNOWN_LABEL]
        if known_candidates:
            best_known = max(
                known_candidates,
                key=lambda sid: (counts[sid], weighted_scores[sid]),
            )
            best_count = counts[best_known]
            ratio = best_count / float(total_votes)
            mean_sim = float(np.mean(sims_by_id[best_known]))

            if best_count >= min_votes and ratio >= min_vote_ratio:
                self.confirmed_student_id = best_known
                self.confirmed_student_name = names[best_known]
                self.confirmed_confidence = mean_sim
                return TrackIdentityStatus(
                    track_id=self.track_id,
                    bbox=self.bbox,
                    student_id=best_known,
                    student_name=names[best_known],
                    confidence=mean_sim,
                    confirmed=True,
                    vote_count=best_count,
                    total_votes=total_votes,
                )

            # Still gathering consistent votes before confirming attendance
            return TrackIdentityStatus(
                track_id=self.track_id,
                bbox=self.bbox,
                student_id=best_known,
                student_name=names[best_known],
                confidence=mean_sim,
                confirmed=False,
                vote_count=best_count,
                total_votes=total_votes,
            )

        # Only UNKNOWN observations accumulated
        unknown_sims = sims_by_id.get(config.UNKNOWN_LABEL, [0.0])
        return TrackIdentityStatus(
            track_id=self.track_id,
            bbox=self.bbox,
            student_id=config.UNKNOWN_LABEL,
            student_name=config.UNKNOWN_LABEL,
            confidence=float(np.mean(unknown_sims)),
            confirmed=False,
            vote_count=counts.get(config.UNKNOWN_LABEL, 0),
            total_votes=total_votes,
        )


class MultiFaceTracker:
    """Manages face tracks with Kalman prediction, IoU + Hungarian matching, and voting."""

    def __init__(
        self,
        iou_threshold: float = config.TRACK_IOU_THRESHOLD,
        max_age: int = config.TRACK_MAX_AGE,
        min_votes: int = config.TRACK_MIN_VOTES_FOR_CONFIRMATION,
        min_vote_ratio: float = config.TRACK_MIN_VOTE_RATIO,
        vote_window: int = config.TRACK_VOTE_WINDOW,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.min_votes = int(min_votes)
        self.min_vote_ratio = float(min_vote_ratio)
        self.vote_window = int(vote_window)

        self._next_track_id = 1
        self.tracks: List[FaceTrack] = []

    def reset(self) -> None:
        self._next_track_id = 1
        self.tracks.clear()

    def update(
        self,
        detections: List[Tuple[Tuple[int, int, int, int], Optional[TrackObservation]]],
    ) -> List[TrackIdentityStatus]:
        """Associate current frame detections with existing tracks and return active statuses."""
        # Step 1: Kalman prediction for all active tracks
        predicted_boxes: List[Tuple[int, int, int, int]] = []
        for track in self.tracks:
            predicted_boxes.append(track.predict())

        det_boxes = [item[0] for item in detections]
        det_obs = [item[1] for item in detections]

        matched_track_indices = set()
        matched_det_indices = set()

        # Step 2: Hungarian assignment over (1 - IoU) cost matrix
        if predicted_boxes and det_boxes:
            iou_mat = compute_iou_matrix(predicted_boxes, det_boxes)
            cost_mat = 1.0 - iou_mat
            row_ind, col_ind = linear_sum_assignment(cost_mat)

            for r, c in zip(row_ind, col_ind):
                if iou_mat[r, c] >= self.iou_threshold:
                    self.tracks[r].update(det_boxes[c], det_obs[c])
                    matched_track_indices.add(r)
                    matched_det_indices.add(c)

        # Step 3: Spawn new tracks for unmatched detections
        for det_idx, (bbox, obs) in enumerate(detections):
            if det_idx not in matched_det_indices:
                new_track = FaceTrack(
                    track_id=self._next_track_id,
                    initial_bbox=bbox,
                    vote_window=self.vote_window,
                )
                self._next_track_id += 1
                if obs is not None:
                    new_track.observations.append(obs)
                self.tracks.append(new_track)

        # Step 4: Prune expired tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # Step 5: Return identity status for currently visible tracks
        statuses: List[TrackIdentityStatus] = []
        for track in self.tracks:
            if track.time_since_update == 0:
                statuses.append(
                    track.get_identity_status(
                        min_votes=self.min_votes,
                        min_vote_ratio=self.min_vote_ratio,
                    )
                )
        return statuses
