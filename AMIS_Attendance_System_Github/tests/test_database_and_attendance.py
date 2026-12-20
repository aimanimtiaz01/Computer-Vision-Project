"""Unit and integration tests for SQLite persistence, incremental enrollment, and attendance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from modules.attendance import AttendanceManager
from modules.database import DatabaseManager
from utils.report_generator import compute_date_summary, compute_student_summary, export_records_to_csv


def _unit_vec(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_incremental_registration_and_deactivation(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test_amis.db")

    # Register initial 3 students (Amna, Manahil, Saim)
    db.add_student("S-001", "Amna", "CS", "7th")
    db.add_student("S-002", "Manahil", "CS", "7th")
    db.add_student("S-003", "Saim", "CS", "7th")

    db.add_face_reference("S-001", "img1.jpg", _unit_vec(1), "SFace_2021dec", 0.9, "enrollment_video")
    db.add_face_reference("S-002", "img2.jpg", _unit_vec(2), "SFace_2021dec", 0.9, "enrollment_video")
    db.add_face_reference("S-003", "img3.jpg", _unit_vec(3), "SFace_2021dec", 0.9, "enrollment_video")

    # Duplicate ID must be rejected
    with pytest.raises(ValueError, match="Duplicate"):
        db.add_student("S-001", "Duplicate Amna", "CS", "7th")

    # Incrementally add a 4th student without touching existing 3 embeddings
    db.add_student("S-004", "Zainab", "SE", "5th")
    db.add_face_reference("S-004", "img4.jpg", _unit_vec(4), "SFace_2021dec", 0.85, "image_upload")

    active_gallery = db.get_active_embeddings_index()
    active_ids = {sid for sid, _, _ in active_gallery}
    assert active_ids == {"S-001", "S-002", "S-003", "S-004"}

    # Deactivate S-003 and verify exclusion from active embeddings while student record stays
    db.set_student_active("S-003", False)
    active_after = {sid for sid, _, _ in db.get_active_embeddings_index()}
    assert active_after == {"S-001", "S-002", "S-004"}
    assert db.get_student("S-003")["is_active"] == 0


def test_session_roster_attendance_duplicate_prevention_and_csv(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test_att.db")
    att = AttendanceManager(db)

    # 4 registered students, but session roster contains only 3 of them
    for idx, name in enumerate(["Amna", "Manahil", "Saim", "Zainab"], start=1):
        db.add_student(f"S-00{idx}", name, "CS", "7th")

    session = att.create_session(
        course_name="Computer Vision",
        class_semester="BSCS-7",
        session_date="2026-12-14",
        start_time="09:00:00",
        roster_student_ids=["S-001", "S-002", "S-003"],
        session_code="CV-001",
    )
    sid = session["session_id"]

    # Automatic recognition marks S-001 PRESENT
    ok, msg = att.record_confirmed_recognition(sid, "S-001", 0.72, source="auto_video")
    assert ok is True
    assert msg == "marked"

    # Duplicate automatic recognition for S-001 in same session must be prevented
    ok_dup, msg_dup = att.record_confirmed_recognition(sid, "S-001", 0.75, source="auto_video")
    assert ok_dup is False
    assert msg_dup == "duplicate_prevented"

    # UNKNOWN face must never create an attendance record
    ok_unk, msg_unk = att.record_confirmed_recognition(sid, "UNKNOWN", 0.12, source="auto_video")
    assert ok_unk is False
    assert msg_unk == "unknown_ignored"

    # Student not in this session's roster must not be marked
    ok_out, msg_out = att.record_confirmed_recognition(sid, "S-004", 0.80, source="auto_video")
    assert ok_out is False
    assert msg_out == "not_in_session_roster"

    # Finalize marks S-002 and S-003 ABSENT -> 1/3 = 33.33%
    metrics = att.finalize_session(sid)
    assert metrics.roster_total == 3
    assert metrics.present_count == 1
    assert metrics.absent_count == 2
    assert metrics.attendance_percentage == pytest.approx(33.33, abs=0.01)

    # Manual override distinguishes source and logs audit trail
    ok_ov, msg_ov = att.manual_override(sid, "S-002", "PRESENT", reason="Camera angle occluded")
    assert ok_ov is True
    assert msg_ov == "updated"

    updated_metrics = att.compute_session_metrics(sid)
    assert updated_metrics.present_count == 2
    assert updated_metrics.absent_count == 1
    assert updated_metrics.attendance_percentage == pytest.approx(66.67, abs=0.01)

    audit = db.get_audit_trail(session_id=sid)
    assert any(a["source"] == "manual_override" and a["student_id"] == "S-002" for a in audit)

    # Search & CSV export verification
    records = db.search_attendance_records(search_query="Amna")
    assert len(records) == 1
    assert records[0]["status"] == "PRESENT"

    all_records = db.search_attendance_records(session_id=sid)
    stu_df = compute_student_summary(all_records)
    date_df = compute_date_summary(all_records)
    assert len(stu_df) == 3
    assert len(date_df) == 1

    csv_path, csv_bytes = export_records_to_csv(all_records, output_dir=tmp_path)
    assert csv_path.exists()
    assert b"S-001" in csv_bytes
    assert b"manual_override" in csv_bytes
