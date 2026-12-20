"""High-level attendance orchestration built on top of DatabaseManager."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import config
from modules.database import DatabaseManager


@dataclass
class SessionMetrics:
    """Computed attendance metrics for a session's selected class roster."""

    session_id: int
    roster_total: int
    present_count: int
    absent_count: int
    attendance_percentage: float


class AttendanceManager:
    """Handles session creation, duplicate-safe marking, overrides, and summaries."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create_session(
        self,
        course_name: str,
        class_semester: str,
        session_date: str,
        start_time: str,
        roster_student_ids: List[str],
        session_code: Optional[str] = None,
        source_type: str = "video",
    ) -> Dict[str, Any]:
        return self.db.create_session(
            course_name=course_name,
            class_semester=class_semester,
            session_date=session_date,
            start_time=start_time,
            roster_student_ids=roster_student_ids,
            session_code=session_code,
            source_type=source_type,
        )

    def record_confirmed_recognition(
        self,
        session_id: int,
        student_id: str,
        confidence: float,
        source: str = "auto_video",
        timestamp: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Mark a confirmed registered student PRESENT while blocking duplicates and UNKNOWN."""
        if not student_id or student_id == config.UNKNOWN_LABEL:
            return False, "unknown_ignored"

        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return self.db.mark_attendance(
            session_id=session_id,
            student_id=student_id,
            status="PRESENT",
            timestamp=ts,
            confidence=float(confidence),
            recognition_source=source,
            notes="Confirmed by multi-frame recognition" if "video" in source or "webcam" in source else "Confirmed by image recognition",
            allow_overwrite=False,
        )

    def manual_override(
        self,
        session_id: int,
        student_id: str,
        status: str,
        reason: str = "Manual instructor correction",
    ) -> Tuple[bool, str]:
        """Allow the instructor to manually mark or correct a student's status."""
        return self.db.mark_attendance(
            session_id=session_id,
            student_id=student_id,
            status=status,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            confidence=None,
            recognition_source="manual_override",
            notes=reason,
            allow_overwrite=True,
        )

    def finalize_session(self, session_id: int) -> SessionMetrics:
        """Mark unmarked roster students ABSENT, close session, and return metrics."""
        self.db.finalize_session_absences(session_id)
        return self.compute_session_metrics(session_id)

    def compute_session_metrics(self, session_id: int) -> SessionMetrics:
        """Compute Present, Absent, and Percentage strictly against the session roster."""
        records = self.db.get_session_attendance(session_id)
        roster_total = len(records)
        present_count = sum(1 for r in records if r["status"] == "PRESENT")
        absent_count = max(0, roster_total - present_count)
        pct = (present_count / roster_total * 100.0) if roster_total > 0 else 0.0
        return SessionMetrics(
            session_id=session_id,
            roster_total=roster_total,
            present_count=present_count,
            absent_count=absent_count,
            attendance_percentage=round(pct, 2),
        )
