"""Central configuration for AMIS Automated Attendance Module."""

from pathlib import Path

# Project Root & Directory Structure
BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
ENROLLMENT_VIDEOS_DIR = DATASET_DIR / "enrollment_videos"
FACE_IMAGES_DIR = DATASET_DIR / "face_images"
CLASSROOM_VIDEOS_DIR = DATASET_DIR / "classroom_videos"

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
PROCESSED_FRAMES_DIR = OUTPUTS_DIR / "processed_frames"
REPORTS_DIR = OUTPUTS_DIR / "reports"

DATABASE_PATH = DATA_DIR / "amis_attendance.db"

# Pretrained Model Configuration (OpenCV Zoo YuNet + SFace)
DETECTION_MODEL_NAME = "YuNet_2023mar"
RECOGNITION_MODEL_NAME = "SFace_2021dec"

YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

SFACE_MODEL_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

# Preprocessing Defaults
DEFAULT_MAX_FRAME_WIDTH = 1280
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# Face Detection & Quality Filtering Defaults
MIN_DETECTION_CONFIDENCE = 0.65
DETECTION_NMS_THRESHOLD = 0.30
DETECTION_TOP_K = 5000

MIN_FACE_SIZE_PX = 40
MIN_BLUR_LAPLACIAN_VAR = 35.0
MIN_BRIGHTNESS = 35.0
MAX_BRIGHTNESS = 230.0
MIN_LANDMARK_SPREAD_RATIO = 0.12  # inter-ocular distance relative to face box width

# Enrollment Video Extraction Defaults
ENROLLMENT_SAMPLE_INTERVAL_SEC = 0.5
ENROLLMENT_MAX_SAMPLES = 20
ENROLLMENT_DEDUP_HIST_CORR_THRESHOLD = 0.96
ENROLLMENT_CROP_PADDING_RATIO = 0.25

# Face Recognition Defaults
# OpenCV SFace official cosine similarity threshold is ~0.363.
# Slightly higher default (0.38) reduces false positives on unknown faces.
RECOGNITION_COSINE_THRESHOLD = 0.38
UNKNOWN_LABEL = "UNKNOWN"

# Multi-Frame Tracking & Identity Voting Defaults
TRACK_IOU_THRESHOLD = 0.25
TRACK_MAX_AGE = 15
TRACK_MIN_HITS = 2
TRACK_MIN_VOTES_FOR_CONFIRMATION = 3
TRACK_MIN_VOTE_RATIO = 0.60
TRACK_VOTE_WINDOW = 15

# Application Metadata
APP_TITLE = "AMIS – Intelligent Attendance Management System"
APP_SUBTITLE = "Tier 2: Automated Attendance Module (Computer Vision)"


def ensure_directories() -> None:
    """Create all required local project directories if they do not exist."""
    for directory in (
        DATASET_DIR,
        ENROLLMENT_VIDEOS_DIR,
        FACE_IMAGES_DIR,
        CLASSROOM_VIDEOS_DIR,
        MODELS_DIR,
        DATA_DIR,
        OUTPUTS_DIR,
        PROCESSED_FRAMES_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
