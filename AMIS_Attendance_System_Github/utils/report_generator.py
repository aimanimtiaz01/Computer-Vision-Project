"""CSV report generation and Pandas analytics aggregation helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

import config


def records_to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert attendance record dicts into a structured DataFrame."""
    if not records:
        return pd.DataFrame(
            columns=[
                "session_id",
                "session_code",
                "session_date",
                "start_time",
                "course_name",
                "class_semester",
                "student_id",
                "student_name",
                "department",
                "status",
                "timestamp",
                "confidence",
                "recognition_source",
                "notes",
            ]
        )
    df = pd.DataFrame(records)
    if "first_seen_timestamp" in df.columns and "timestamp" not in df.columns:
        df = df.rename(columns={"first_seen_timestamp": "timestamp"})
    if "confidence" in df.columns:
        df["confidence"] = df["confidence"].apply(
            lambda v: round(float(v), 4) if pd.notna(v) and v is not None else None
        )
    return df


def compute_student_summary(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Aggregate present/absent counts and attendance percentage per student."""
    df = records_to_dataframe(records)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "student_id",
                "student_name",
                "total_sessions",
                "present_count",
                "absent_count",
                "attendance_percentage",
            ]
        )

    grouped = (
        df.groupby(["student_id", "student_name"], as_index=False)
        .agg(
            total_sessions=("session_id", "count"),
            present_count=("status", lambda s: int((s == "PRESENT").sum())),
            absent_count=("status", lambda s: int((s == "ABSENT").sum())),
        )
    )
    grouped["attendance_percentage"] = (
        grouped["present_count"] / grouped["total_sessions"].clip(lower=1) * 100.0
    ).round(2)
    return grouped.sort_values(by="attendance_percentage", ascending=False)


def compute_date_summary(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Aggregate present/absent counts and attendance percentage per date."""
    df = records_to_dataframe(records)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "session_date",
                "total_entries",
                "present_count",
                "absent_count",
                "attendance_percentage",
            ]
        )

    grouped = (
        df.groupby("session_date", as_index=False)
        .agg(
            total_entries=("student_id", "count"),
            present_count=("status", lambda s: int((s == "PRESENT").sum())),
            absent_count=("status", lambda s: int((s == "ABSENT").sum())),
        )
    )
    grouped["attendance_percentage"] = (
        grouped["present_count"] / grouped["total_entries"].clip(lower=1) * 100.0
    ).round(2)
    return grouped.sort_values(by="session_date", ascending=True)


def export_records_to_csv(
    records: List[Dict[str, Any]],
    output_dir: Path = config.REPORTS_DIR,
    filename_prefix: str = "amis_attendance_report",
) -> Tuple[Path, bytes]:
    """Export attendance records to a timestamped CSV file and return `(path, csv_bytes)`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = records_to_dataframe(records)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"{filename_prefix}_{stamp}.csv"
    csv_text = df.to_csv(index=False)
    out_path.write_text(csv_text, encoding="utf-8")
    return out_path, csv_text.encode("utf-8")
