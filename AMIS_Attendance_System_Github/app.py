"""AMIS – Intelligent Attendance Management System (Streamlit Frontend).

Tier 2: Automated Attendance Module (Computer Vision)
Uses OpenCV Zoo YuNet (detection + 5-point landmarks) and SFace (alignment + 128-D embeddings)
with Kalman + IoU + Hungarian multi-frame tracking and SQLite persistence.
"""

from __future__ import annotations

import shutil
import tempfile
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
from modules.attendance import AttendanceManager
from modules.database import DatabaseManager
from modules.evaluation import (
    LabeledSample,
    evaluate_recognition_pipeline,
    split_held_out_gallery_and_probe,
)
from modules.face_detection import YuNetFaceDetector
from modules.face_quality import assess_face_quality
from modules.face_recognition import FaceMatcher, SFaceRecognizer
from modules.preprocessing import apply_clahe_bgr, bgr_to_rgb, crop_face_with_padding, resize_frame
from modules.tracking import MultiFaceTracker
from modules.video_processing import (
    ClassroomRecognitionPipeline,
    EnrollmentVideoProcessor,
)
from utils.helpers import decode_uploaded_image, ensure_models_available, sanitize_identifier
from utils.report_generator import (
    compute_date_summary,
    compute_student_summary,
    export_records_to_csv,
    records_to_dataframe,
)

# Ensure directory structure exists on startup
config.ensure_directories()

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Academic Blue, White & Teal Theme Styling
st.markdown(
    """
    <style>
    :root {
        --amis-blue: #0F4C81;
        --amis-teal: #0D9488;
        --amis-light: #F4F8FB;
        --amis-border: #D8E4EE;
    }
    .stApp {
        background-color: #F8FAFC;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B3960 0%, #0F4C81 65%, #0D6E7A 100%);
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] * {
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] * {
        color: #0F172A !important;
    }
    .amis-header {
        background: linear-gradient(90deg, #0F4C81 0%, #0D9488 100%);
        padding: 1.1rem 1.5rem;
        border-radius: 10px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 76, 129, 0.14);
    }
    .amis-header h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .amis-header p {
        margin: 0.25rem 0 0 0;
        font-size: 0.92rem;
        color: #E0F2FE;
    }
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #D8E4EE;
        border-top: 4px solid #0D9488;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 4px rgba(15, 76, 129, 0.06);
    }
    .metric-card-blue {
        border-top-color: #0F4C81;
    }
    .metric-label {
        font-size: 0.80rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F4C81;
        margin-top: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_database() -> DatabaseManager:
    return DatabaseManager(config.DATABASE_PATH)


@st.cache_resource
def load_cv_models(
    det_conf: float = config.MIN_DETECTION_CONFIDENCE,
) -> Tuple[Optional[YuNetFaceDetector], Optional[SFaceRecognizer], str]:
    """Load YuNet and SFace models if present locally; return clear message if missing."""
    if not config.YUNET_MODEL_PATH.exists() or not config.SFACE_MODEL_PATH.exists():
        return (
            None,
            None,
            "Pretrained ONNX models are not yet downloaded in `models/`. "
            "Click 'Verify / Download Models' in the sidebar or run `setup.bat`.",
        )
    try:
        detector = YuNetFaceDetector(
            model_path=config.YUNET_MODEL_PATH,
            score_threshold=det_conf,
        )
        recognizer = SFaceRecognizer(model_path=config.SFACE_MODEL_PATH)
        return detector, recognizer, "Models loaded (YuNet_2023mar + SFace_2021dec)"
    except Exception as exc:
        return None, None, f"Failed to load CV models: {exc}"


def render_page_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="amis-header"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, blue: bool = False) -> None:
    cls = "metric-card metric-card-blue" if blue else "metric-card"
    st.markdown(
        f'<div class="{cls}"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def build_matcher_from_db(
    db: DatabaseManager, student_ids: Optional[List[str]] = None
) -> FaceMatcher:
    matcher = FaceMatcher(model_name=config.RECOGNITION_MODEL_NAME)
    gallery = db.get_active_embeddings_index(student_ids=student_ids)
    matcher.load_gallery(gallery)
    return matcher


def save_uploaded_temp_video(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return Path(tmp.name)


# ==============================================================================
# PAGE 1: DASHBOARD
# ==============================================================================
def page_dashboard(db: DatabaseManager) -> None:
    render_page_banner(
        config.APP_TITLE,
        "Academic Monitoring & Automated Facial Recognition Attendance Overview",
    )

    sessions = db.list_sessions()
    selected_session_id: Optional[int] = None
    if sessions:
        session_options = {
            f"{s['session_code']} | {s['course_name']} ({s['session_date']})": s["session_id"]
            for s in sessions
        }
        chosen_label = st.selectbox(
            "Select Attendance Session for Summary",
            options=list(session_options.keys()),
        )
        selected_session_id = session_options[chosen_label]

    summary = db.get_dashboard_summary(session_id=selected_session_id)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_metric_card("Registered Students", str(summary["total_registered_students"]), blue=True)
    with c2:
        render_metric_card("Active Students", str(summary["active_students"]))
    with c3:
        render_metric_card("Total Sessions", str(summary["total_sessions"]), blue=True)
    with c4:
        render_metric_card(
            "Present / Absent (Session)",
            f"{summary['present_count']} / {summary['absent_count']}",
        )
    with c5:
        render_metric_card(
            "Session Attendance %",
            f"{summary['attendance_percentage']:.1f}%",
            blue=True,
        )

    st.markdown("---")
    col_left, col_right = st.columns([1.2, 1.0])

    with col_left:
        st.subheader("Session Attendance Breakdown")
        if sessions:
            chart_rows = []
            for s in reversed(sessions[:12]):
                roster_sz = int(s["roster_size"])
                pres = int(s["present_count"])
                absc = max(0, roster_sz - pres)
                chart_rows.append(
                    {
                        "Session": s["session_code"] or f"#{s['session_id']}",
                        "Present": pres,
                        "Absent": absc,
                    }
                )
            df_chart = pd.DataFrame(chart_rows).set_index("Session")
            st.bar_chart(df_chart, color=["#0D9488", "#94A3B8"])
        else:
            st.info(
                "No attendance sessions created yet. Register students and create a session "
                "on the **Attendance Session** page."
            )

    with col_right:
        st.subheader("Recent Attendance Activity")
        recent = summary["recent_activity"]
        if recent:
            df_recent = pd.DataFrame(recent)[
                [
                    "changed_at",
                    "session_code",
                    "student_id",
                    "student_name",
                    "new_status",
                    "source",
                ]
            ]
            st.dataframe(df_recent, use_container_width=True, hide_index=True)
        else:
            st.info("No attendance activity recorded yet.")


# ==============================================================================
# PAGE 2: STUDENT REGISTRATION & MANAGEMENT (INCREMENTAL)
# ==============================================================================
def page_student_registration(
    db: DatabaseManager,
    detector: Optional[YuNetFaceDetector],
    recognizer: Optional[SFaceRecognizer],
) -> None:
    render_page_banner(
        "Student Registration & Management",
        "Register students incrementally with face images or enrollment videos; review, edit, or deactivate anytime.",
    )

    tab_add, tab_manage = st.tabs(["➕ Add New / Enroll Student", "👥 Manage Registered Students"])

    with tab_add:
        if detector is None or recognizer is None:
            st.warning(
                "CV models are required for face detection and embedding extraction. "
                "Use the sidebar button to download YuNet & SFace models first."
            )
            return

        st.subheader("1. Student Profile Details")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            student_id = st.text_input("Student ID *", placeholder="e.g., AMIS-2026-001")
        with col2:
            student_name = st.text_input("Student Name *", placeholder="e.g., Amna")
        with col3:
            department = st.text_input("Department *", value="Computer Science")
        with col4:
            semester = st.text_input("Semester *", value="7th")

        enroll_mode = st.radio(
            "2. Choose Biometric Enrollment Source",
            options=["Upload Multiple Face Images", "Upload Enrollment Video"],
            horizontal=True,
        )

        if enroll_mode == "Upload Multiple Face Images":
            uploaded_imgs = st.file_uploader(
                "Upload multiple clear face images (JPG/PNG)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
            use_clahe = st.checkbox("Apply CLAHE lighting normalization", value=True, key="reg_img_clahe")

            if st.button("Register Student & Generate Embeddings", type="primary"):
                if not student_id.strip() or not student_name.strip():
                    st.error("Student ID and Student Name are required.")
                    return
                if not uploaded_imgs:
                    st.error("Please upload at least one face image.")
                    return
                if db.get_student(student_id.strip()) is not None:
                    st.error(
                        f"Student ID '{student_id.strip()}' already exists. "
                        "Use the Manage Registered Students tab to update or add samples."
                    )
                    return

                student_dir = config.FACE_IMAGES_DIR / sanitize_identifier(student_id)
                student_dir.mkdir(parents=True, exist_ok=True)

                valid_samples: List[Tuple[Path, np.ndarray, float]] = []
                rejected_msgs: List[str] = []

                for idx, up_file in enumerate(uploaded_imgs, start=1):
                    bgr = decode_uploaded_image(up_file.getvalue())
                    resized = resize_frame(bgr, max_width=config.DEFAULT_MAX_FRAME_WIDTH)
                    proc = apply_clahe_bgr(resized) if use_clahe else resized
                    dets = detector.detect(proc)
                    if not dets:
                        rejected_msgs.append(f"{up_file.name}: no face detected")
                        continue

                    primary = dets[0]
                    qual = assess_face_quality(proc, primary.bbox, landmarks=primary.landmarks)
                    if not qual.passed:
                        rejected_msgs.append(f"{up_file.name}: rejected ({', '.join(qual.reasons)})")
                        continue

                    _, emb = recognizer.align_and_extract(proc, primary)
                    crop = crop_face_with_padding(resized, primary.bbox)
                    out_path = student_dir / f"img_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{idx:02d}.jpg"
                    cv2.imwrite(str(out_path), crop)
                    valid_samples.append((out_path, emb, qual.quality_score))

                if not valid_samples:
                    st.error(
                        "No valid face samples passed quality filtering. "
                        f"Details: {'; '.join(rejected_msgs)}"
                    )
                    return

                db.add_student(student_id, student_name, department, semester)
                for path, emb, qscore in valid_samples:
                    db.add_face_reference(
                        student_id=student_id,
                        image_path=str(path),
                        embedding=emb,
                        model_name=recognizer.model_name,
                        quality_score=qscore,
                        source_type="image_upload",
                    )

                st.success(
                    f"Registered **{student_name.strip()}** (`{student_id.strip()}`) with "
                    f"**{len(valid_samples)}** quality-checked reference embeddings!"
                )
                if rejected_msgs:
                    st.warning("Some uploaded images were skipped: " + " | ".join(rejected_msgs))

        else:
            st.info(
                "Upload an individual student enrollment video (e.g., `amna.mp4`, `manahil.mp4`, `saim.mp4`). "
                "The filename is never trusted as an ID — enter the verified Student ID and Name above."
            )
            col_v1, col_v2, col_v3 = st.columns(3)
            with col_v1:
                sample_interval = st.slider(
                    "Frame Sampling Interval (sec)", 0.2, 2.0, config.ENROLLMENT_SAMPLE_INTERVAL_SEC, 0.1
                )
            with col_v2:
                max_samples = st.slider("Max Extracted Samples", 5, 40, config.ENROLLMENT_MAX_SAMPLES, 1)
            with col_v3:
                use_clahe_vid = st.checkbox("Apply CLAHE", value=True, key="reg_vid_clahe")

            video_file = st.file_uploader(
                "Upload Enrollment Video (MP4 / AVI / MOV)",
                type=["mp4", "avi", "mov", "mkv"],
                key="enroll_vid_upload",
            )

            if st.button("Extract & Review Face Samples"):
                if not student_id.strip():
                    st.error("Please enter a Student ID before extracting samples.")
                elif video_file is None:
                    st.error("Please upload an enrollment video file.")
                else:
                    temp_vid = save_uploaded_temp_video(video_file)
                    try:
                        # Save extracted previews in a staging directory until user confirms
                        staging_dir = config.PROCESSED_FRAMES_DIR / "staging"
                        if staging_dir.exists():
                            shutil.rmtree(staging_dir, ignore_errors=True)
                        processor = EnrollmentVideoProcessor(
                            detector=detector,
                            recognizer=recognizer,
                            use_clahe=use_clahe_vid,
                        )
                        with st.spinner("Sampling video, filtering blur/size, and deduplicating..."):
                            report = processor.extract_samples(
                                video_path=temp_vid,
                                student_id=student_id.strip(),
                                output_root=staging_dir,
                                sample_interval_sec=sample_interval,
                                max_samples=max_samples,
                            )
                        st.session_state["enroll_staging_report"] = report
                        st.session_state["enroll_staging_student_id"] = student_id.strip()
                        st.session_state["enroll_staging_use_clahe"] = use_clahe_vid
                    finally:
                        temp_vid.unlink(missing_ok=True)

            staging_report = st.session_state.get("enroll_staging_report")
            if staging_report is not None:
                st.markdown("#### Extraction Statistics")
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Frames Sampled", staging_report.frames_sampled)
                m2.metric("Faces Detected", staging_report.faces_detected)
                m3.metric("Rejected Blur", staging_report.rejected_blur)
                m4.metric("Rejected Size/Pose", staging_report.rejected_size + staging_report.rejected_pose)
                m5.metric("Rejected Duplicates", staging_report.rejected_duplicate)
                m6.metric("Saved Samples", staging_report.samples_saved)

                if staging_report.samples:
                    st.markdown("#### Review Extracted Samples (uncheck unsuitable frames)")
                    keep_flags: Dict[int, bool] = {}
                    cols = st.columns(5)
                    for idx, smp in enumerate(staging_report.samples):
                        with cols[idx % 5]:
                            st.image(
                                str(smp.image_path),
                                caption=f"t={smp.timestamp_sec}s | Q={smp.quality_score:.2f}",
                                use_container_width=True,
                            )
                            keep_flags[idx] = st.checkbox(
                                "Keep", value=True, key=f"keep_sample_{idx}"
                            )

                    if st.button("Save Registration to Database", type="primary"):
                        if not student_id.strip() or not student_name.strip():
                            st.error("Student ID and Student Name are required.")
                        elif db.get_student(student_id.strip()) is not None:
                            st.error(f"Duplicate Student ID '{student_id.strip()}'.")
                        else:
                            selected = [
                                smp for idx, smp in enumerate(staging_report.samples) if keep_flags.get(idx, False)
                            ]
                            if not selected:
                                st.error("Select at least one extracted face sample to save.")
                            else:
                                # Prepare and validate embeddings BEFORE inserting student row
                                prepared_samples: List[Tuple[object, np.ndarray]] = []
                                use_clahe_saved = st.session_state.get("enroll_staging_use_clahe", True)
                                for smp in selected:
                                    if not smp.image_path.exists():
                                        continue
                                    emb = smp.embedding
                                    if emb is None:
                                        # Fallback only if sample was created without a recognizer
                                        bgr = cv2.imread(str(smp.image_path))
                                        if bgr is None:
                                            continue
                                        proc = apply_clahe_bgr(bgr) if use_clahe_saved else bgr
                                        dets = detector.detect(proc)
                                        if not dets:
                                            continue
                                        _, emb = recognizer.align_and_extract(proc, dets[0])
                                    prepared_samples.append((smp, emb))

                                if not prepared_samples:
                                    st.error(
                                        "Failed to generate any valid face embeddings from the selected samples. "
                                        "Student record was not created."
                                    )
                                else:
                                    final_dir = config.FACE_IMAGES_DIR / sanitize_identifier(student_id)
                                    final_dir.mkdir(parents=True, exist_ok=True)

                                    db.add_student(student_id, student_name, department, semester)
                                    saved_count = 0
                                    for smp, emb in prepared_samples:
                                        dest_path = final_dir / smp.image_path.name
                                        shutil.copy2(smp.image_path, dest_path)
                                        db.add_face_reference(
                                            student_id=student_id,
                                            image_path=str(dest_path),
                                            embedding=emb,
                                            model_name=recognizer.model_name,
                                            quality_score=smp.quality_score,
                                            source_type="enrollment_video",
                                        )
                                        saved_count += 1

                                    st.session_state.pop("enroll_staging_report", None)
                                    st.success(
                                        f"Saved **{student_name.strip()}** (`{student_id.strip()}`) "
                                        f"with **{saved_count}** face embeddings! Immediately active for recognition."
                                    )
                else:
                    st.warning("No usable faces were extracted from the uploaded video.")

    with tab_manage:
        counts = db.get_student_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Active Students", counts["active_students"])
        c2.metric("Deactivated Students", counts["inactive_students"])
        c3.metric("Total Registered", counts["total_students"])

        col_s1, col_s2 = st.columns([2, 1])
        with col_s1:
            search_q = st.text_input("Search by Student ID, Name, or Department", key="manage_search")
        with col_s2:
            show_inactive = st.checkbox("Include deactivated students", value=True)

        students = db.list_students(active_only=not show_inactive, search_query=search_q)
        if not students:
            st.info("No students match the current filter.")
            return

        df_students = pd.DataFrame(students)[
            ["student_id", "name", "department", "semester", "sample_count", "is_active", "created_at"]
        ].copy()
        df_students["status"] = df_students["is_active"].apply(lambda v: "Active" if v == 1 else "Deactivated")
        st.dataframe(
            df_students[["student_id", "name", "department", "semester", "sample_count", "status", "created_at"]],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### View, Edit, or Deactivate Student")
        sel_options = {f"{s['student_id']} — {s['name']}": s["student_id"] for s in students}
        chosen_key = st.selectbox("Select Student", list(sel_options.keys()), key="manage_select_student")
        chosen_sid = sel_options[chosen_key]
        stu = db.get_student(chosen_sid)

        if stu is not None:
            col_e1, col_e2 = st.columns([1.2, 1.0])
            with col_e1:
                with st.form("edit_student_form"):
                    new_name = st.text_input("Name", value=stu["name"])
                    new_dept = st.text_input("Department", value=stu["department"])
                    new_sem = st.text_input("Semester", value=stu["semester"])
                    submitted = st.form_submit_button("Update Student Info")
                    if submitted:
                        db.update_student(chosen_sid, new_name, new_dept, new_sem)
                        st.success(f"Updated profile for `{chosen_sid}`.")
                        st.rerun()

                if stu["is_active"] == 1:
                    if st.button("Deactivate Student", type="secondary"):
                        db.set_student_active(chosen_sid, False)
                        st.warning(f"Deactivated `{chosen_sid}`. Excluded from future recognition.")
                        st.rerun()
                else:
                    if st.button("Reactivate Student", type="primary"):
                        db.set_student_active(chosen_sid, True)
                        st.success(f"Reactivated `{chosen_sid}`.")
                        st.rerun()

            with col_e2:
                refs = db.get_face_references(chosen_sid)
                st.write(f"**Stored Face References ({len(refs)})**")
                if refs:
                    ref_cols = st.columns(3)
                    for idx, ref in enumerate(refs[:9]):
                        with ref_cols[idx % 3]:
                            p = Path(ref["image_path"])
                            if p.exists():
                                st.image(str(p), caption=f"Q={ref['quality_score']:.2f}", use_container_width=True)
                            if st.button("Delete", key=f"del_ref_{ref['id']}"):
                                deleted_path = db.delete_face_reference(int(ref["id"]))
                                if deleted_path and Path(deleted_path).exists():
                                    Path(deleted_path).unlink(missing_ok=True)
                                st.rerun()


# ==============================================================================
# PAGE 3: FACE RECOGNITION
# ==============================================================================
def page_face_recognition(
    db: DatabaseManager,
    detector: Optional[YuNetFaceDetector],
    recognizer: Optional[SFaceRecognizer],
) -> None:
    render_page_banner(
        "Face Recognition Sandbox",
        "Test multi-face detection, quality filtering, alignment, and cosine similarity matching.",
    )
    if detector is None or recognizer is None:
        st.warning("Load YuNet & SFace models from the sidebar first.")
        return

    matcher = build_matcher_from_db(db)
    st.caption(
        f"Active gallery: **{matcher.enrolled_student_count}** registered active students | "
        f"Detection: `{detector.model_name}` | Recognition: `{recognizer.model_name}`"
    )

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        threshold = st.slider(
            "Cosine Similarity Threshold", 0.20, 0.75, config.RECOGNITION_COSINE_THRESHOLD, 0.01
        )
    with col_cfg2:
        min_face = st.slider("Minimum Face Size (px)", 20, 120, config.MIN_FACE_SIZE_PX, 5)
    with col_cfg3:
        use_clahe = st.checkbox("Enable CLAHE Enhancement", value=True, key="rec_clahe")

    pipeline = ClassroomRecognitionPipeline(
        detector=detector,
        recognizer=recognizer,
        matcher=matcher,
        use_clahe=use_clahe,
        similarity_threshold=threshold,
        min_face_size_px=min_face,
    )

    input_mode = st.radio(
        "Select Input Source",
        options=["Image Upload", "Recorded Video Upload", "Webcam Capture"],
        horizontal=True,
    )

    if input_mode == "Image Upload":
        img_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if img_file is not None:
            bgr = decode_uploaded_image(img_file.getvalue())
            res = pipeline.process_single_image(bgr)
            c1, c2 = st.columns(2)
            with c1:
                st.image(bgr_to_rgb(resize_frame(bgr)), caption="Original Image", use_container_width=True)
            with c2:
                st.image(
                    bgr_to_rgb(res.annotated_bgr),
                    caption=f"Detected & Recognized ({res.processing_ms:.1f} ms)",
                    use_container_width=True,
                )
            _render_face_events_table(res)

    elif input_mode == "Webcam Capture":
        cam_img = st.camera_input("Capture frame from webcam")
        if cam_img is not None:
            bgr = decode_uploaded_image(cam_img.getvalue())
            res = pipeline.process_single_image(bgr)
            c1, c2 = st.columns(2)
            with c1:
                st.image(bgr_to_rgb(resize_frame(bgr)), caption="Webcam Input", use_container_width=True)
            with c2:
                st.image(
                    bgr_to_rgb(res.annotated_bgr),
                    caption=f"Recognition Output ({res.processing_ms:.1f} ms)",
                    use_container_width=True,
                )
            _render_face_events_table(res)

    else:
        vid_file = st.file_uploader("Upload recorded video (MP4/AVI/MOV)", type=["mp4", "avi", "mov"])
        stride = st.slider("Process Every Nth Frame", 1, 10, 3)
        if vid_file is not None and st.button("Run Video Recognition", type="primary"):
            tmp_path = save_uploaded_temp_video(vid_file)
            try:
                tracker = MultiFaceTracker()
                with st.spinner("Running Kalman + IoU + Hungarian multi-frame recognition..."):
                    summary = pipeline.process_video_with_tracking(
                        video_path=tmp_path,
                        tracker=tracker,
                        frame_stride=stride,
                    )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Frames Processed", summary.frames_processed)
                m2.metric("Effective FPS", f"{summary.effective_fps:.1f}")
                m3.metric("Confirmed Students", len(summary.confirmed_identities))
                m4.metric("Unknown Tracks", summary.unknown_tracks_observed)

                if summary.confirmed_identities:
                    rows = [
                        {"Student ID": sid, "Name": name, "Confidence": round(conf, 3), "First Seen": ts}
                        for sid, (name, conf, ts) in summary.confirmed_identities.items()
                    ]
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                if summary.sample_annotated_frames:
                    st.markdown("#### Sample Annotated Frames")
                    cols = st.columns(min(3, len(summary.sample_annotated_frames)))
                    for idx, frm in enumerate(summary.sample_annotated_frames[:3]):
                        cols[idx].image(bgr_to_rgb(frm), use_container_width=True)
            finally:
                tmp_path.unlink(missing_ok=True)


def _render_face_events_table(res) -> None:
    st.subheader(f"Recognition Summary ({len(res.faces)} faces detected)")
    if not res.faces:
        st.info("No faces detected in the input.")
        return
    rows = []
    for idx, ev in enumerate(res.faces, start=1):
        if ev.match is None:
            status_lbl = "REJECTED (Quality)"
            sid = "-"
            sname = "-"
            sim = 0.0
        elif ev.match.is_known:
            status_lbl = "RECOGNIZED"
            sid = ev.match.student_id
            sname = ev.match.student_name
            sim = ev.match.similarity
        else:
            status_lbl = "UNKNOWN"
            sid = config.UNKNOWN_LABEL
            sname = config.UNKNOWN_LABEL
            sim = ev.match.similarity
        rows.append(
            {
                "Face #": idx,
                "Result": status_lbl,
                "Student ID": sid,
                "Student Name": sname,
                "Cosine Similarity": round(sim, 4),
                "Det. Confidence": round(ev.detection_confidence, 3),
                "Blur Var": round(ev.quality.blur_score, 1),
                "Quality Notes": ", ".join(ev.quality.reasons) or "OK",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 4: ATTENDANCE SESSION
# ==============================================================================
def page_attendance_session(
    db: DatabaseManager,
    detector: Optional[YuNetFaceDetector],
    recognizer: Optional[SFaceRecognizer],
) -> None:
    render_page_banner(
        "Attendance Session",
        "Create class sessions with dynamic rosters, process classroom video/webcam, and prevent duplicate marking.",
    )
    att_mgr = AttendanceManager(db)
    active_students = db.list_students(active_only=True)

    with st.expander("➕ Create New Attendance Session", expanded=len(db.list_sessions()) == 0):
        if not active_students:
            st.warning("No active students registered yet. Add students first on Page 2.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                course_name = st.text_input("Course / Subject *", value="Computer Vision")
            with c2:
                class_sem = st.text_input("Class / Semester *", value="BSCS-7")
            with c3:
                ses_date = st.date_input("Session Date", value=date.today())
            with c4:
                ses_time = st.time_input("Start Time", value=datetime.now().time().replace(microsecond=0))

            session_code = st.text_input("Optional Session Identifier", placeholder="Auto-generated if blank")
            roster_map = {f"{s['student_id']} — {s['name']} ({s['department']})": s["student_id"] for s in active_students}
            selected_roster_labels = st.multiselect(
                "Select Class Roster (attendance % is computed strictly against this roster)",
                options=list(roster_map.keys()),
                default=list(roster_map.keys()),
            )
            if st.button("Create Attendance Session", type="primary"):
                if not course_name.strip() or not selected_roster_labels:
                    st.error("Course name and at least one roster student are required.")
                else:
                    try:
                        created = att_mgr.create_session(
                            course_name=course_name,
                            class_semester=class_sem,
                            session_date=ses_date.strftime("%Y-%m-%d"),
                            start_time=ses_time.strftime("%H:%M:%S"),
                            roster_student_ids=[roster_map[lbl] for lbl in selected_roster_labels],
                            session_code=session_code,
                        )
                        st.session_state["active_session_id"] = created["session_id"]
                        st.success(f"Created session **{created['session_code']}** ({created['roster_size']} students).")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

    sessions = db.list_sessions()
    if not sessions:
        return

    session_labels = {
        f"{s['session_code']} | {s['course_name']} | {s['session_date']} [{s['status'].upper()}]": s["session_id"]
        for s in sessions
    }
    default_idx = 0
    if "active_session_id" in st.session_state:
        for i, sid in enumerate(session_labels.values()):
            if sid == st.session_state["active_session_id"]:
                default_idx = i
                break

    chosen_label = st.selectbox("Active Session", list(session_labels.keys()), index=default_idx)
    session_id = session_labels[chosen_label]
    session_info = db.get_session(session_id)
    roster = db.get_session_roster(session_id)
    roster_ids = [r["student_id"] for r in roster]

    kpi_placeholder = st.empty()

    def _render_session_kpis() -> None:
        metrics = att_mgr.compute_session_metrics(session_id)
        with kpi_placeholder.container():
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric("Roster Size", metrics.roster_total)
            col_m2.metric("Present", metrics.present_count)
            col_m3.metric("Absent", metrics.absent_count)
            col_m4.metric("Attendance %", f"{metrics.attendance_percentage:.1f}%")

    _render_session_kpis()

    st.markdown("---")
    if detector is None or recognizer is None:
        st.warning("Load CV models from the sidebar to run automated recognition.")
    else:
        matcher = build_matcher_from_db(db, student_ids=roster_ids)
        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            threshold = st.slider(
                "Recognition Threshold", 0.20, 0.75, config.RECOGNITION_COSINE_THRESHOLD, 0.01, key="att_thresh"
            )
        with col_p2:
            min_votes = st.slider("Min Consistent Frames (Video)", 1, 10, config.TRACK_MIN_VOTES_FOR_CONFIRMATION)
        with col_p3:
            frame_stride = st.slider("Frame Sampling Stride", 1, 10, 3, key="att_stride")

        pipeline = ClassroomRecognitionPipeline(
            detector=detector,
            recognizer=recognizer,
            matcher=matcher,
            similarity_threshold=threshold,
        )

        src_tab = st.radio(
            "Classroom Input Source",
            ["Recorded Classroom Video", "Webcam Capture", "Classroom Image"],
            horizontal=True,
        )

        if src_tab == "Recorded Classroom Video":
            vid_file = st.file_uploader("Upload Classroom Video", type=["mp4", "avi", "mov"], key="att_vid")
            if vid_file is not None and st.button("Process Classroom Video & Mark Attendance", type="primary"):
                tmp_vid = save_uploaded_temp_video(vid_file)
                progress_bar = st.progress(0)
                preview_slot = st.empty()
                marked_events: List[str] = []

                def on_confirmed(sid: str, sname: str, conf: float, ts: str) -> None:
                    inserted, reason = att_mgr.record_confirmed_recognition(
                        session_id=session_id,
                        student_id=sid,
                        confidence=conf,
                        source="auto_video",
                        timestamp=ts,
                    )
                    if inserted:
                        marked_events.append(f"Marked PRESENT: {sname} ({sid}) conf={conf:.2f}")

                def on_preview(proc_idx: int, annotated_bgr: np.ndarray, _statuses) -> None:
                    if proc_idx % 5 == 1:
                        preview_slot.image(
                            bgr_to_rgb(annotated_bgr),
                            caption=f"Processed Frame #{proc_idx}",
                            use_container_width=True,
                        )

                def on_progress(frames_read: int, total_frames: int) -> None:
                    if total_frames > 0:
                        pct = min(99, max(0, int(round((frames_read / float(total_frames)) * 100))))
                    else:
                        pct = min(95, int(round(95.0 * frames_read / (frames_read + 150.0))))
                    progress_bar.progress(pct)

                try:
                    tracker = MultiFaceTracker(min_votes=min_votes)
                    summary = pipeline.process_video_with_tracking(
                        video_path=tmp_vid,
                        tracker=tracker,
                        frame_stride=frame_stride,
                        on_confirmed=on_confirmed,
                        on_frame_preview=on_preview,
                        on_progress=on_progress,
                    )
                    progress_bar.progress(100)
                    _render_session_kpis()
                    st.success(
                        f"Processed {summary.frames_processed} frames at {summary.effective_fps:.1f} FPS. "
                        f"Newly marked: {len(marked_events)}. Unknown tracks ignored: {summary.unknown_tracks_observed}."
                    )
                    if marked_events:
                        st.write("\n".join(f"- {m}" for m in marked_events))
                finally:
                    tmp_vid.unlink(missing_ok=True)

        elif src_tab == "Webcam Capture":
            cam_frame = st.camera_input("Capture Classroom Frame", key="att_cam")
            if cam_frame is not None:
                bgr = decode_uploaded_image(cam_frame.getvalue())
                res = pipeline.process_single_image(bgr)
                st.image(bgr_to_rgb(res.annotated_bgr), caption="Webcam Recognition", use_container_width=True)
                marked_now = []
                for ev in res.faces:
                    if ev.match and ev.match.is_known:
                        ok, msg = att_mgr.record_confirmed_recognition(
                            session_id=session_id,
                            student_id=ev.match.student_id,
                            confidence=ev.match.similarity,
                            source="auto_webcam",
                        )
                        marked_now.append(f"{ev.match.student_name} ({ev.match.student_id}): {msg}")
                _render_session_kpis()
                if marked_now:
                    st.info(" | ".join(marked_now))

        else:
            cls_img = st.file_uploader("Upload Classroom Photo", type=["jpg", "jpeg", "png"], key="att_img")
            if cls_img is not None and st.button("Recognize & Mark Attendance", type="primary"):
                bgr = decode_uploaded_image(cls_img.getvalue())
                res = pipeline.process_single_image(bgr)
                st.image(bgr_to_rgb(res.annotated_bgr), caption="Classroom Recognition Result", use_container_width=True)
                for ev in res.faces:
                    if ev.match and ev.match.is_known:
                        att_mgr.record_confirmed_recognition(
                            session_id=session_id,
                            student_id=ev.match.student_id,
                            confidence=ev.match.similarity,
                            source="auto_image",
                        )
                st.rerun()

    st.markdown("---")
    col_act1, col_act2 = st.columns([1.4, 1.0])
    with col_act1:
        st.subheader("Session Roster Attendance")
        ses_records = db.get_session_attendance(session_id)
        if ses_records:
            df_ses = pd.DataFrame(ses_records)[
                [
                    "student_id",
                    "student_name",
                    "status",
                    "first_seen_timestamp",
                    "confidence",
                    "recognition_source",
                    "notes",
                ]
            ]
            st.dataframe(df_ses, use_container_width=True, hide_index=True)

        if session_info and session_info["status"] != "closed":
            if st.button("Finalize Session & Mark Remaining Roster ABSENT"):
                final_metrics = att_mgr.finalize_session(session_id)
                st.success(
                    f"Session finalized: {final_metrics.present_count} Present, "
                    f"{final_metrics.absent_count} Absent ({final_metrics.attendance_percentage:.1f}%)."
                )
                st.rerun()

    with col_act2:
        st.subheader("Manual Instructor Correction")
        if roster:
            r_map = {f"{r['student_id']} — {r['name']}": r["student_id"] for r in roster}
            sel_stu = st.selectbox("Student", list(r_map.keys()), key="override_stu")
            new_status = st.radio("Set Status", ["PRESENT", "ABSENT"], horizontal=True, key="override_stat")
            reason = st.text_input("Correction Reason", value="Verified manually by instructor")
            if st.button("Apply Manual Override"):
                att_mgr.manual_override(
                    session_id=session_id,
                    student_id=r_map[sel_stu],
                    status=new_status,
                    reason=reason,
                )
                st.success("Manual override recorded in attendance & audit log.")
                st.rerun()


# ==============================================================================
# PAGE 5: ATTENDANCE RECORDS
# ==============================================================================
def page_attendance_records(db: DatabaseManager) -> None:
    render_page_banner(
        "Attendance Records & Audit Trail",
        "Search, filter, and audit all automatic recognition and manual override attendance records.",
    )
    sessions = db.list_sessions()
    courses = ["All"] + sorted({s["course_name"] for s in sessions})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        q = st.text_input("Search (ID / Name / Course / Session)")
    with c2:
        course_filter = st.selectbox("Subject / Course", courses)
    with c3:
        status_filter = st.selectbox("Status", ["All", "PRESENT", "ABSENT"])
    with c4:
        use_date_filter = st.checkbox("Filter by Date Range", value=False)

    d_from: Optional[str] = None
    d_to: Optional[str] = None
    if use_date_filter:
        dc1, dc2 = st.columns(2)
        with dc1:
            d_from = st.date_input("From Date", value=date.today()).strftime("%Y-%m-%d")
        with dc2:
            d_to = st.date_input("To Date", value=date.today()).strftime("%Y-%m-%d")

    records = db.search_attendance_records(
        search_query=q,
        date_from=d_from,
        date_to=d_to,
        course_name=course_filter,
        status=status_filter,
    )
    df = records_to_dataframe(records)
    display_cols = [
        "student_id",
        "student_name",
        "session_date",
        "course_name",
        "session_code",
        "status",
        "timestamp",
        "confidence",
        "recognition_source",
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    with st.expander("View Attendance Audit Trail (Automatic + Manual Overrides)"):
        audit = db.get_audit_trail(limit=100)
        if audit:
            st.dataframe(pd.DataFrame(audit), use_container_width=True, hide_index=True)
        else:
            st.info("Audit log is currently empty.")


# ==============================================================================
# PAGE 6: REPORTS AND ANALYTICS
# ==============================================================================
def page_reports_analytics(db: DatabaseManager) -> None:
    render_page_banner(
        "Reports & Analytics",
        "Date-wise and student-wise attendance summaries, charts, and CSV exports.",
    )
    records = db.search_attendance_records()
    if not records:
        st.info("No attendance records available yet.")
        return

    df_all = records_to_dataframe(records)
    total_entries = len(df_all)
    present_total = int((df_all["status"] == "PRESENT").sum())
    absent_total = int((df_all["status"] == "ABSENT").sum())
    overall_pct = (present_total / total_entries * 100.0) if total_entries > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Roster Entries", total_entries)
    m2.metric("Total Present", present_total)
    m3.metric("Total Absent", absent_total)
    m4.metric("Overall Attendance %", f"{overall_pct:.1f}%")

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Date-Wise Attendance")
        df_date = compute_date_summary(records)
        st.dataframe(df_date, use_container_width=True, hide_index=True)
        if not df_date.empty:
            st.bar_chart(
                df_date.set_index("session_date")[["present_count", "absent_count"]],
                color=["#0D9488", "#94A3B8"],
            )

    with col_r:
        st.subheader("Student-Wise Attendance")
        df_stu = compute_student_summary(records)
        st.dataframe(df_stu, use_container_width=True, hide_index=True)
        if not df_stu.empty:
            st.bar_chart(
                df_stu.set_index("student_name")[["attendance_percentage"]],
                color=["#0F4C81"],
            )

    st.markdown("---")
    st.subheader("Export Attendance Report (CSV)")
    if st.button("Generate & Save CSV Report"):
        saved_path, csv_bytes = export_records_to_csv(records)
        st.session_state["latest_csv_bytes"] = csv_bytes
        st.session_state["latest_csv_name"] = saved_path.name
        st.success(f"Saved report to `{saved_path}`")

    if "latest_csv_bytes" in st.session_state:
        st.download_button(
            label="⬇ Download CSV Report",
            data=st.session_state["latest_csv_bytes"],
            file_name=st.session_state["latest_csv_name"],
            mime="text/csv",
        )


# ==============================================================================
# PAGE 7: MODEL EVALUATION & DIAGNOSTICS
# ==============================================================================
def page_evaluation(
    db: DatabaseManager,
    detector: Optional[YuNetFaceDetector],
    recognizer: Optional[SFaceRecognizer],
) -> None:
    render_page_banner(
        "Evaluation & Diagnostics",
        "Held-out sample recognition evaluation, detection rate, precision/recall/F1, and throughput metrics.",
    )
    if detector is None or recognizer is None:
        st.warning("Load YuNet & SFace models from the sidebar first.")
        return

    st.markdown(
        f"**Active Detection Model:** `{detector.model_name}` (`{config.YUNET_MODEL_PATH.name}`)  \n"
        f"**Active Recognition Model:** `{recognizer.model_name}` (`{config.SFACE_MODEL_PATH.name}`)  \n"
        "**Tracking Pipeline:** Face-level 8-state Linear Kalman Filter + IoU + Hungarian Assignment + Multi-Frame Voting"
    )

    students = db.list_students(active_only=True)
    if len(students) < 2:
        st.info("Register at least 2 students with multiple face samples each to run held-out evaluation.")
        return

    probe_ratio = st.slider("Held-Out Probe Split Ratio", 0.15, 0.50, 0.30, 0.05)
    eval_thresh = st.slider(
        "Evaluation Cosine Threshold", 0.20, 0.75, config.RECOGNITION_COSINE_THRESHOLD, 0.01
    )

    if st.button("Run Held-Out Biometric Evaluation", type="primary"):
        folder_map: Dict[str, List[Path]] = {}
        name_map: Dict[str, str] = {}
        for s in students:
            refs = db.get_face_references(s["student_id"])
            paths = [Path(r["image_path"]) for r in refs if Path(r["image_path"]).exists()]
            if len(paths) >= 2:
                folder_map[s["student_id"]] = paths
                name_map[s["student_id"]] = s["name"]

        if not folder_map:
            st.warning("Need at least 2 stored reference images per student to create a held-out split.")
            return

        gallery_paths, probes = split_held_out_gallery_and_probe(folder_map, probe_ratio=probe_ratio)
        eval_matcher = FaceMatcher(model_name=recognizer.model_name)
        for sid, paths in gallery_paths.items():
            for p in paths:
                img = cv2.imread(str(p))
                if img is None:
                    continue
                dets = detector.detect(img)
                if not dets:
                    continue
                _, emb = recognizer.align_and_extract(img, dets[0])
                eval_matcher.add_student_embedding(sid, name_map[sid], emb)

        metrics = evaluate_recognition_pipeline(
            detector=detector,
            recognizer=recognizer,
            matcher=eval_matcher,
            probe_samples=probes,
            similarity_threshold=eval_thresh,
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Detection Rate", f"{metrics.detection_rate * 100:.1f}%")
        c2.metric("Accuracy", f"{metrics.accuracy * 100:.1f}%")
        c3.metric("Macro F1", f"{metrics.macro_f1:.3f}")
        c4.metric("Avg Latency", f"{metrics.avg_latency_ms:.1f} ms")
        c5.metric("Throughput", f"{metrics.fps:.1f} FPS")
        st.caption(metrics.notes)
        if metrics.per_class_stats:
            st.dataframe(pd.DataFrame.from_dict(metrics.per_class_stats, orient="index"))


# ==============================================================================
# MAIN SIDEBAR & ROUTER
# ==============================================================================
def main() -> None:
    db = get_database()

    with st.sidebar:
        st.markdown("## 🎓 AMIS Attendance")
        st.caption("Tier 2 • Academic Monitoring")
        page = st.radio(
            "Navigation",
            [
                "Dashboard",
                "Student Registration",
                "Face Recognition",
                "Attendance Session",
                "Attendance Records",
                "Reports & Analytics",
                "Evaluation & Diagnostics",
            ],
        )

        st.markdown("---")
        st.markdown("**CV Engine Status**")
        detector, recognizer, status_msg = load_cv_models()
        if detector is not None and recognizer is not None:
            st.success(status_msg)
        else:
            st.warning(status_msg)
            if st.button("Verify / Download Models"):
                with st.spinner("Downloading OpenCV Zoo YuNet & SFace ONNX models..."):
                    results = ensure_models_available()
                for m_name, (ok, msg) in results.items():
                    if ok:
                        st.success(f"{m_name}: {msg}")
                    else:
                        st.error(f"{m_name}: {msg}")
                load_cv_models.clear()
                st.rerun()

    if page == "Dashboard":
        page_dashboard(db)
    elif page == "Student Registration":
        page_student_registration(db, detector, recognizer)
    elif page == "Face Recognition":
        page_face_recognition(db, detector, recognizer)
    elif page == "Attendance Session":
        page_attendance_session(db, detector, recognizer)
    elif page == "Attendance Records":
        page_attendance_records(db)
    elif page == "Reports & Analytics":
        page_reports_analytics(db)
    elif page == "Evaluation & Diagnostics":
        page_evaluation(db, detector, recognizer)


if __name__ == "__main__":
    main()
