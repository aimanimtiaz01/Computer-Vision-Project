"""SQLite persistence layer with safe schema migrations and parameterized SQL."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

import config


def _utc_now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class DatabaseManager:
    """Manages local SQLite storage for students, embeddings, sessions, and attendance."""

    SCHEMA_VERSION = 1

    def __init__(self, db_path: Path | str = config.DATABASE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_and_migrate()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_and_migrate(self) -> None:
        """Create schema safely and apply any pending versioned migrations."""
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL,
                    description TEXT NOT NULL
                );
                """
            )
            cur = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations;")
            current_version = int(cur.fetchone()["v"])

            if current_version < 1:
                self._apply_v1_schema(conn)
                conn.execute(
                    """
                    INSERT INTO schema_migrations (version, applied_at, description)
                    VALUES (?, ?, ?);
                    """,
                    (1, _utc_now_iso(), "Initial AMIS attendance schema"),
                )

    @staticmethod
    def _apply_v1_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                semester TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS face_references (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                image_path TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                quality_score REAL,
                source_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS attendance_sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_code TEXT UNIQUE,
                course_name TEXT NOT NULL,
                class_semester TEXT NOT NULL,
                session_date TEXT NOT NULL,
                start_time TEXT NOT NULL,
                source_type TEXT NOT NULL DEFAULT 'video',
                status TEXT NOT NULL DEFAULT 'open',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS session_roster (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                student_id TEXT NOT NULL,
                UNIQUE(session_id, student_id),
                FOREIGN KEY (session_id) REFERENCES attendance_sessions(session_id) ON DELETE CASCADE,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            );

            CREATE TABLE IF NOT EXISTS attendance_records (
                record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                student_id TEXT NOT NULL,
                status TEXT NOT NULL,
                first_seen_timestamp TEXT NOT NULL,
                confidence REAL,
                recognition_source TEXT NOT NULL,
                notes TEXT,
                updated_at TEXT NOT NULL,
                UNIQUE(session_id, student_id),
                FOREIGN KEY (session_id) REFERENCES attendance_sessions(session_id) ON DELETE CASCADE,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            );

            CREATE TABLE IF NOT EXISTS attendance_audit_log (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                student_id TEXT NOT NULL,
                previous_status TEXT,
                new_status TEXT NOT NULL,
                confidence REAL,
                source TEXT NOT NULL,
                reason TEXT,
                changed_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES attendance_sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_face_refs_student ON face_references(student_id);
            CREATE INDEX IF NOT EXISTS idx_records_session ON attendance_records(session_id);
            CREATE INDEX IF NOT EXISTS idx_records_student ON attendance_records(student_id);
            CREATE INDEX IF NOT EXISTS idx_roster_session ON session_roster(session_id);
            """
        )

    # ------------------------------------------------------------------
    # Student Management (Incremental & Non-Destructive)
    # ------------------------------------------------------------------
    def add_student(
        self,
        student_id: str,
        name: str,
        department: str,
        semester: str,
    ) -> Dict[str, Any]:
        """Register a new student; rejects duplicate student IDs."""
        sid = student_id.strip()
        sname = name.strip()
        dept = department.strip()
        sem = semester.strip()
        if not sid or not sname:
            raise ValueError("Student ID and Student Name are required.")

        now = _utc_now_iso()
        with self._connection() as conn:
            existing = conn.execute(
                "SELECT student_id FROM students WHERE student_id = ?;", (sid,)
            ).fetchone()
            if existing is not None:
                raise ValueError(f"Duplicate Student ID '{sid}' already exists.")

            conn.execute(
                """
                INSERT INTO students (student_id, name, department, semester, is_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, 1, ?, ?);
                """,
                (sid, sname, dept, sem, now, now),
            )
        return self.get_student(sid)  # type: ignore[return-value]

    def update_student(
        self,
        student_id: str,
        name: str,
        department: str,
        semester: str,
    ) -> Dict[str, Any]:
        """Update student profile metadata without touching attendance history or embeddings."""
        sid = student_id.strip()
        now = _utc_now_iso()
        with self._connection() as conn:
            cur = conn.execute(
                """
                UPDATE students
                SET name = ?, department = ?, semester = ?, updated_at = ?
                WHERE student_id = ?;
                """,
                (name.strip(), department.strip(), semester.strip(), now, sid),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Student '{sid}' not found.")
        return self.get_student(sid)  # type: ignore[return-value]

    def set_student_active(self, student_id: str, is_active: bool) -> None:
        """Activate or deactivate a student while preserving attendance audit history."""
        now = _utc_now_iso()
        with self._connection() as conn:
            cur = conn.execute(
                """
                UPDATE students
                SET is_active = ?, updated_at = ?
                WHERE student_id = ?;
                """,
                (1 if is_active else 0, now, student_id.strip()),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Student '{student_id}' not found.")

    def get_student(self, student_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT s.*, COUNT(fr.id) AS sample_count
                FROM students s
                LEFT JOIN face_references fr ON fr.student_id = s.student_id
                WHERE s.student_id = ?
                GROUP BY s.student_id;
                """,
                (student_id.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def list_students(
        self,
        active_only: bool = True,
        search_query: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return students with their reference sample count, optionally filtered."""
        clauses: List[str] = []
        params: List[Any] = []
        if active_only:
            clauses.append("s.is_active = 1")
        if search_query and search_query.strip():
            pattern = f"%{search_query.strip()}%"
            clauses.append("(s.student_id LIKE ? OR s.name LIKE ? OR s.department LIKE ?)")
            params.extend([pattern, pattern, pattern])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT s.*, COUNT(fr.id) AS sample_count
            FROM students s
            LEFT JOIN face_references fr ON fr.student_id = s.student_id
            {where_sql}
            GROUP BY s.student_id
            ORDER BY s.created_at DESC, s.name ASC;
        """
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_student_counts(self) -> Dict[str, int]:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_students,
                    COALESCE(SUM(CASE WHEN is_active = 1 THEN 1 ELSE 0 END), 0) AS active_students,
                    COALESCE(SUM(CASE WHEN is_active = 0 THEN 1 ELSE 0 END), 0) AS inactive_students
                FROM students;
                """
            ).fetchone()
            return dict(row)

    # ------------------------------------------------------------------
    # Face Reference Images & Embeddings
    # ------------------------------------------------------------------
    def add_face_reference(
        self,
        student_id: str,
        image_path: str,
        embedding: np.ndarray,
        model_name: str,
        quality_score: float,
        source_type: str,
    ) -> int:
        """Persist a single face reference image path and float32 embedding."""
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        now = _utc_now_iso()
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO face_references (
                    student_id, image_path, embedding, embedding_dim,
                    model_name, quality_score, source_type, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    student_id.strip(),
                    str(image_path),
                    vec.tobytes(),
                    int(vec.shape[0]),
                    model_name,
                    float(quality_score),
                    source_type,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_face_references(self, student_id: str) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, student_id, image_path, embedding_dim, model_name,
                       quality_score, source_type, created_at
                FROM face_references
                WHERE student_id = ?
                ORDER BY id ASC;
                """,
                (student_id.strip(),),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_face_reference(self, ref_id: int) -> Optional[str]:
        """Delete a face reference row and return its image_path so caller can clean up file."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT image_path FROM face_references WHERE id = ?;", (ref_id,)
            ).fetchone()
            if row is None:
                return None
            conn.execute("DELETE FROM face_references WHERE id = ?;", (ref_id,))
            return str(row["image_path"])

    def get_active_embeddings_index(
        self,
        student_ids: Optional[List[str]] = None,
        model_name: Optional[str] = None,
    ) -> List[Tuple[str, str, np.ndarray]]:
        """Load embeddings strictly for ACTIVE students (optionally filtered to a roster)."""
        clauses = ["s.is_active = 1"]
        params: List[Any] = []

        if student_ids is not None:
            if len(student_ids) == 0:
                return []
            placeholders = ",".join(["?"] * len(student_ids))
            clauses.append(f"s.student_id IN ({placeholders})")
            params.extend(student_ids)

        if model_name:
            clauses.append("fr.model_name = ?")
            params.append(model_name)

        where_sql = " AND ".join(clauses)
        sql = f"""
            SELECT s.student_id, s.name, fr.embedding, fr.embedding_dim
            FROM face_references fr
            INNER JOIN students s ON s.student_id = fr.student_id
            WHERE {where_sql}
            ORDER BY s.student_id, fr.id;
        """
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        gallery: List[Tuple[str, str, np.ndarray]] = []
        for row in rows:
            vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            if vec.shape[0] == int(row["embedding_dim"]):
                gallery.append((str(row["student_id"]), str(row["name"]), vec))
        return gallery

    # ------------------------------------------------------------------
    # Attendance Sessions & Dynamic Class Rosters
    # ------------------------------------------------------------------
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
        """Create an attendance session bound to an explicit class roster."""
        clean_roster = sorted({sid.strip() for sid in roster_student_ids if sid.strip()})
        if not clean_roster:
            raise ValueError("A session requires at least one student in the class roster.")

        now = _utc_now_iso()
        code = session_code.strip() if session_code and session_code.strip() else None

        with self._connection() as conn:
            if code:
                dup = conn.execute(
                    "SELECT session_id FROM attendance_sessions WHERE session_code = ?;",
                    (code,),
                ).fetchone()
                if dup is not None:
                    raise ValueError(f"Session identifier '{code}' already exists.")

            cur = conn.execute(
                """
                INSERT INTO attendance_sessions (
                    session_code, course_name, class_semester, session_date,
                    start_time, source_type, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'open', ?);
                """,
                (
                    code,
                    course_name.strip(),
                    class_semester.strip(),
                    session_date.strip(),
                    start_time.strip(),
                    source_type,
                    now,
                ),
            )
            session_id = int(cur.lastrowid)

            if not code:
                auto_code = f"SES-{session_date.replace('-', '')}-{session_id:04d}"
                conn.execute(
                    "UPDATE attendance_sessions SET session_code = ? WHERE session_id = ?;",
                    (auto_code, session_id),
                )

            conn.executemany(
                "INSERT INTO session_roster (session_id, student_id) VALUES (?, ?);",
                [(session_id, sid) for sid in clean_roster],
            )

        return self.get_session(session_id)  # type: ignore[return-value]

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT ses.*, COUNT(sr.student_id) AS roster_size
                FROM attendance_sessions ses
                LEFT JOIN session_roster sr ON sr.session_id = ses.session_id
                WHERE ses.session_id = ?
                GROUP BY ses.session_id;
                """,
                (session_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    ses.*,
                    COUNT(DISTINCT sr.student_id) AS roster_size,
                    COALESCE(SUM(CASE WHEN ar.status = 'PRESENT' THEN 1 ELSE 0 END), 0) AS present_count
                FROM attendance_sessions ses
                LEFT JOIN session_roster sr ON sr.session_id = ses.session_id
                LEFT JOIN attendance_records ar
                    ON ar.session_id = ses.session_id AND ar.student_id = sr.student_id
                GROUP BY ses.session_id
                ORDER BY ses.session_date DESC, ses.start_time DESC, ses.session_id DESC;
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session_roster(self, session_id: int) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT s.*
                FROM session_roster sr
                INNER JOIN students s ON s.student_id = sr.student_id
                WHERE sr.session_id = ?
                ORDER BY s.name ASC;
                """,
                (session_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def close_session(self, session_id: int) -> None:
        with self._connection() as conn:
            conn.execute(
                "UPDATE attendance_sessions SET status = 'closed' WHERE session_id = ?;",
                (session_id,),
            )

    # ------------------------------------------------------------------
    # Attendance Marking, Duplicate Prevention & Audit Trail
    # ------------------------------------------------------------------
    def mark_attendance(
        self,
        session_id: int,
        student_id: str,
        status: str,
        timestamp: Optional[str] = None,
        confidence: Optional[float] = None,
        recognition_source: str = "auto_video",
        notes: Optional[str] = None,
        allow_overwrite: bool = False,
    ) -> Tuple[bool, str]:
        """Insert or manually update an attendance record with audit logging.

        When `allow_overwrite=False` (automatic recognition), duplicate entries
        for the same `(session_id, student_id)` are strictly rejected.
        """
        sid = student_id.strip()
        ts = timestamp or _utc_now_iso()
        now = _utc_now_iso()
        norm_status = status.strip().upper()
        if norm_status not in ("PRESENT", "ABSENT"):
            raise ValueError(f"Unsupported attendance status '{status}'.")

        with self._connection() as conn:
            in_roster = conn.execute(
                "SELECT 1 FROM session_roster WHERE session_id = ? AND student_id = ?;",
                (session_id, sid),
            ).fetchone()
            if in_roster is None:
                return False, "not_in_session_roster"

            existing = conn.execute(
                """
                SELECT record_id, status
                FROM attendance_records
                WHERE session_id = ? AND student_id = ?;
                """,
                (session_id, sid),
            ).fetchone()

            if existing is None:
                conn.execute(
                    """
                    INSERT INTO attendance_records (
                        session_id, student_id, status, first_seen_timestamp,
                        confidence, recognition_source, notes, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        session_id,
                        sid,
                        norm_status,
                        ts,
                        confidence,
                        recognition_source,
                        notes,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO attendance_audit_log (
                        session_id, student_id, previous_status, new_status,
                        confidence, source, reason, changed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (session_id, sid, None, norm_status, confidence, recognition_source, notes, now),
                )
                return True, "marked"

            prev_status = str(existing["status"])
            if not allow_overwrite:
                return False, "duplicate_prevented"

            conn.execute(
                """
                UPDATE attendance_records
                SET status = ?, confidence = COALESCE(?, confidence),
                    recognition_source = ?, notes = ?, updated_at = ?
                WHERE record_id = ?;
                """,
                (
                    norm_status,
                    confidence,
                    recognition_source,
                    notes,
                    now,
                    int(existing["record_id"]),
                ),
            )
            conn.execute(
                """
                INSERT INTO attendance_audit_log (
                    session_id, student_id, previous_status, new_status,
                    confidence, source, reason, changed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    session_id,
                    sid,
                    prev_status,
                    norm_status,
                    confidence,
                    recognition_source,
                    notes or "Manual instructor correction",
                    now,
                ),
            )
            return True, "updated"

    def finalize_session_absences(self, session_id: int) -> int:
        """Mark all unmarked students in the session's roster as ABSENT and close session."""
        now = _utc_now_iso()
        marked_absent = 0
        with self._connection() as conn:
            unmarked = conn.execute(
                """
                SELECT sr.student_id
                FROM session_roster sr
                LEFT JOIN attendance_records ar
                    ON ar.session_id = sr.session_id AND ar.student_id = sr.student_id
                WHERE sr.session_id = ? AND ar.record_id IS NULL;
                """,
                (session_id,),
            ).fetchall()

            for row in unmarked:
                sid = str(row["student_id"])
                conn.execute(
                    """
                    INSERT INTO attendance_records (
                        session_id, student_id, status, first_seen_timestamp,
                        confidence, recognition_source, notes, updated_at
                    )
                    VALUES (?, ?, 'ABSENT', ?, 0.0, 'system_absent_finalize', 'Not detected in session', ?);
                    """,
                    (session_id, sid, now, now),
                )
                conn.execute(
                    """
                    INSERT INTO attendance_audit_log (
                        session_id, student_id, previous_status, new_status,
                        confidence, source, reason, changed_at
                    )
                    VALUES (?, ?, NULL, 'ABSENT', 0.0, 'system_absent_finalize', 'Session finalized', ?);
                    """,
                    (session_id, sid, now),
                )
                marked_absent += 1

            conn.execute(
                "UPDATE attendance_sessions SET status = 'closed' WHERE session_id = ?;",
                (session_id,),
            )
        return marked_absent

    def get_session_attendance(self, session_id: int) -> List[Dict[str, Any]]:
        """Return full roster attendance view for a session (showing ABSENT for unmarked)."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    ses.session_id,
                    ses.session_code,
                    ses.course_name,
                    ses.class_semester,
                    ses.session_date,
                    ses.start_time,
                    s.student_id,
                    s.name AS student_name,
                    s.department,
                    s.semester,
                    COALESCE(ar.status, 'ABSENT') AS status,
                    COALESCE(ar.first_seen_timestamp, '-') AS first_seen_timestamp,
                    ar.confidence,
                    COALESCE(ar.recognition_source, 'unmarked') AS recognition_source,
                    COALESCE(ar.notes, '') AS notes
                FROM session_roster sr
                INNER JOIN attendance_sessions ses ON ses.session_id = sr.session_id
                INNER JOIN students s ON s.student_id = sr.student_id
                LEFT JOIN attendance_records ar
                    ON ar.session_id = sr.session_id AND ar.student_id = sr.student_id
                WHERE sr.session_id = ?
                ORDER BY s.name ASC;
                """,
                (session_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def search_attendance_records(
        self,
        search_query: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        course_name: Optional[str] = None,
        session_id: Optional[int] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query attendance records across sessions with optional filters."""
        clauses: List[str] = []
        params: List[Any] = []

        if search_query and search_query.strip():
            pattern = f"%{search_query.strip()}%"
            clauses.append(
                "(s.student_id LIKE ? OR s.name LIKE ? OR ses.course_name LIKE ? OR ses.session_code LIKE ?)"
            )
            params.extend([pattern, pattern, pattern, pattern])

        if date_from:
            clauses.append("ses.session_date >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("ses.session_date <= ?")
            params.append(date_to)
        if course_name and course_name != "All":
            clauses.append("ses.course_name = ?")
            params.append(course_name)
        if session_id is not None:
            clauses.append("ses.session_id = ?")
            params.append(int(session_id))
        if status and status != "All":
            clauses.append("COALESCE(ar.status, 'ABSENT') = ?")
            params.append(status.upper())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                ses.session_id,
                ses.session_code,
                ses.session_date,
                ses.start_time,
                ses.course_name,
                ses.class_semester,
                s.student_id,
                s.name AS student_name,
                s.department,
                COALESCE(ar.status, 'ABSENT') AS status,
                COALESCE(ar.first_seen_timestamp, '-') AS timestamp,
                ar.confidence,
                COALESCE(ar.recognition_source, 'unmarked') AS recognition_source,
                COALESCE(ar.notes, '') AS notes
            FROM session_roster sr
            INNER JOIN attendance_sessions ses ON ses.session_id = sr.session_id
            INNER JOIN students s ON s.student_id = sr.student_id
            LEFT JOIN attendance_records ar
                ON ar.session_id = sr.session_id AND ar.student_id = sr.student_id
            {where_sql}
            ORDER BY ses.session_date DESC, ses.start_time DESC, s.name ASC;
        """
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_audit_trail(
        self, session_id: Optional[int] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        where_sql = "WHERE al.session_id = ?" if session_id is not None else ""
        params: List[Any] = [session_id, limit] if session_id is not None else [limit]
        sql = f"""
            SELECT
                al.audit_id,
                al.session_id,
                ses.session_code,
                ses.course_name,
                al.student_id,
                COALESCE(s.name, al.student_id) AS student_name,
                al.previous_status,
                al.new_status,
                al.confidence,
                al.source,
                al.reason,
                al.changed_at
            FROM attendance_audit_log al
            LEFT JOIN students s ON s.student_id = al.student_id
            LEFT JOIN attendance_sessions ses ON ses.session_id = al.session_id
            {where_sql}
            ORDER BY al.audit_id DESC
            LIMIT ?;
        """
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_dashboard_summary(self, session_id: Optional[int] = None) -> Dict[str, Any]:
        """Compute real database-driven metrics for the Dashboard page."""
        student_counts = self.get_student_counts()
        sessions = self.list_sessions()
        total_sessions = len(sessions)

        selected_session = None
        if sessions:
            if session_id is not None:
                selected_session = next(
                    (s for s in sessions if s["session_id"] == session_id), sessions[0]
                )
            else:
                selected_session = sessions[0]

        if selected_session is not None:
            roster_total = int(selected_session["roster_size"])
            present_count = int(selected_session["present_count"])
            absent_count = max(0, roster_total - present_count)
            pct = (present_count / roster_total * 100.0) if roster_total > 0 else 0.0
        else:
            roster_total = 0
            present_count = 0
            absent_count = 0
            pct = 0.0

        return {
            "total_registered_students": student_counts["total_students"],
            "active_students": student_counts["active_students"],
            "inactive_students": student_counts["inactive_students"],
            "total_sessions": total_sessions,
            "selected_session": selected_session,
            "present_count": present_count,
            "absent_count": absent_count,
            "roster_total": roster_total,
            "attendance_percentage": round(pct, 2),
            "recent_activity": self.get_audit_trail(limit=15),
        }
