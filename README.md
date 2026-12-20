# AMIS – Academic Intelligent Management System

## Attendance Management Module | Computer Vision Project

AMIS (Academic Intelligent Management System) is our Final Year Project (FYP), designed as an academic management solution comprising multiple functional modules.

This repository contains the **AMIS Attendance Management Module**, developed for the Computer Vision course. It is a Python-based application that uses face detection, facial recognition, face tracking, and multi-frame identity verification to automate student attendance management.

The application supports student registration, face enrollment, recognition through images, recorded classroom videos and webcam input, attendance session management, and attendance reporting.

---

## 1. Project Overview

The Attendance Management Module combines computer vision techniques with database-driven attendance management.

Its pipeline detects faces, evaluates face quality, aligns facial images, extracts facial embeddings, and compares them with enrolled student representations. For video and webcam workflows, tracking and multi-frame voting help verify identities across multiple frames before attendance is recorded.

The system uses **YuNet for face detection** and **SFace for face recognition**, with SQLite for storing student information and attendance records.

## 2. Computer Vision Pipeline and Models

The system follows the following processing pipeline:

### 2.1 Frame Preprocessing

**File:** `modules/preprocessing.py`

- Resizes frames while maintaining their aspect ratio.
- Handles image colour-space conversion.
- Applies CLAHE illumination normalization on the L channel of LAB colour space to improve brightness consistency while preserving colour information.

### 2.2 Face Detection and Facial Landmarks

**File:** `modules/face_detection.py`

- Uses **YuNet**, an OpenCV Zoo face-detection model.
- Runs through OpenCV's `cv2.FaceDetectorYN_create` interface.
- Detects face bounding boxes and five facial landmarks.
- Provides facial landmark information for subsequent alignment and quality assessment.

### 2.3 Face Quality Assessment

**File:** `modules/face_quality.py`

Before recognition, detected faces are evaluated using quality checks such as:

- Minimum face size.
- Blur detection using the variance of the Laplacian.
- Brightness and exposure limits.
- Facial landmark spread for filtering unsuitable face orientations or detections.

These checks help prevent poor-quality face crops from entering the recognition pipeline.

### 2.4 Face Tracking and Multi-Frame Voting

**File:** `modules/tracking.py`

For video and webcam processing, the system uses face-level tracking and identity confirmation.

The tracking approach includes:

- An eight-state linear Kalman filter for bounding-box tracking.
- Intersection over Union (IoU) for associating detections.
- Hungarian assignment for matching detections with existing tracks.
- Rolling-window identity voting to establish recognition consensus across multiple frames.

This helps reduce the effect of inconsistent single-frame predictions. The system tracks face bounding boxes rather than performing full-body person tracking.

### 2.5 Facial Alignment and Feature Extraction

**File:** `modules/face_recognition.py`

- Uses **SFace**, an OpenCV Zoo face-recognition model.
- Uses OpenCV's `cv2.FaceRecognizerSF_create` interface.
- Aligns and crops detected faces using five facial landmarks.
- Produces a 128-dimensional facial feature embedding.
- Uses L2-normalized embeddings for comparison.

### 2.6 Face Matching and Unknown Rejection

**File:** `modules/face_recognition.py`

- Compares query-face embeddings with enrolled student embeddings.
- Uses cosine similarity to measure facial-feature similarity.
- Applies a configurable recognition threshold.
- Labels faces below the threshold as `UNKNOWN`.

Unknown faces are not recorded as recognized students for attendance.

---

## 3. Main Application Workflows

### 3.1 Student Registration and Enrollment

The registration workflow supports adding students and enrolling their facial samples.

- Student information is entered explicitly, including Student ID, name, department, and semester.
- Facial samples can be obtained from images or enrollment videos.
- Enrollment videos are sampled at configurable intervals.
- Face quality checks are applied to extracted samples.
- Near-duplicate samples are filtered using HSV histogram correlation.
- Extracted face crops can be reviewed before registration is saved.

The system supports incremental student enrollment without requiring existing student embeddings to be rebuilt.

### 3.2 Image-Based Face Recognition

The application accepts an image, detects faces, evaluates their quality, and compares their embeddings with enrolled student representations.

Recognized identities and unknown faces are handled according to the configured recognition threshold.

### 3.3 Classroom Video and Webcam Attendance

The classroom-recognition workflow processes multiple faces from recorded videos or webcam input.

- Detects and processes faces across frames.
- Associates detections with existing face tracks.
- Applies multi-frame identity voting.
- Uses the selected session's class roster for recognition.
- Ignores unknown identities.
- Prevents duplicate attendance entries within a session.

### 3.4 Attendance Session Management

The attendance module supports:

- Creating attendance sessions.
- Selecting the relevant class roster.
- Recording confirmed student recognition.
- Preventing duplicate attendance entries.
- Applying manual attendance overrides.
- Maintaining attendance records and audit information.
- Finalizing sessions and marking unrecorded roster members absent.

Attendance percentage is calculated using the selected session roster:

`Attendance % = (Present Students / Selected Roster Size) × 100`

### 3.5 Reports and Analytics

The application provides attendance-related records and reporting functionality, including date-wise and student-wise summaries and CSV report export.

---

## 4. Technologies and Models

| Technology | Purpose                                   |
| ---------- | ----------------------------------------- |
| Python     | Main programming language                 |
| Streamlit  | Application interface                     |
| OpenCV     | Computer vision processing                |
| YuNet      | Face detection and five-point landmarks   |
| SFace      | Facial feature extraction and recognition |
| ONNX       | Pretrained model format                   |
| NumPy      | Numerical and embedding operations        |
| SciPy      | Hungarian assignment for tracking         |
| SQLite     | Student and attendance database           |
| Pytest     | Automated testing                         |

### Model Selection

The project uses OpenCV Zoo's YuNet and SFace models.

These models were selected to provide an OpenCV-based ONNX workflow that can run on CPU without requiring a separate custom model-training pipeline.

- **YuNet:** `face_detection_yunet_2023mar.onnx`
- **SFace:** `face_recognition_sface_2021dec.onnx`

The recognition model is SFace; it is not described as a custom-trained model or mislabeled as ArcFace.

---

## 5. Project Structure

```text
AMIS_Attendance_System/
│
├── app.py
├── config.py
├── requirements.txt
├── setup.bat
├── run.bat
├── pytest.ini
│
├── modules/
│   ├── preprocessing.py
│   ├── face_detection.py
│   ├── face_quality.py
│   ├── face_recognition.py
│   ├── tracking.py
│   ├── video_processing.py
│   ├── database.py
│   ├── attendance.py
│   └── evaluation.py
│
├── utils/
│   ├── helpers.py
│   └── report_generator.py
│
├── models/
│   └── Model files downloaded during setup
│
└── tests/
    ├── test_cv_pipeline.py
    ├── test_database_and_attendance.py
    └── test_end_to_end_workflows.py
```

---

## 6. Installation and Execution

**Requirements:** Windows 10/11 and a compatible Python installation.

### Automatic Setup

1. Download or clone this repository.
2. Open the project directory.
3. Run the setup script:

```bat
setup.bat
```

4. Launch the application:

```bat
run.bat
```

### Manual Setup

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Pretrained Model Files

The application requires the YuNet and SFace ONNX model files in the `models/` directory.

The setup script or the application's model verification/download functionality is intended to retrieve the required model files from the official OpenCV Zoo sources.

If downloading manually, place the files in `models/` using the exact filenames:

- `face_detection_yunet_2023mar.onnx`
- `face_recognition_sface_2021dec.onnx`

---

## 7. Dataset and Privacy

The public repository does not include personal student biometric enrollment images, classroom recordings, or private attendance database records.

Users should register authorized student samples through the application for their own testing. Biometric data and attendance records should be handled responsibly and kept in the local application environment.

---

## 8. Automated Testing

The project includes test files covering:

- Computer vision pipeline functionality.
- Database and attendance operations.
- End-to-end application workflows.

Run the test suite from the project environment:

```powershell
pytest -v
```

---

## 9. Project Demonstration

**Attendance Management Module – Demo Video:**
Uploaded on Google Drive (Link submitted in the Assignment Document)

---

## 10. Student Contribution

- **Student:** Aiman Imtiaz Ranjha
- **Contribution:** Development of the AMIS Attendance Management Module
- **Course:** Computer Vision – BSAI (7)
- **Final Year Project:** AMIS – Academic Intelligent Management System
