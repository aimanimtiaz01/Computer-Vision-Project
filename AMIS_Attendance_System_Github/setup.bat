@echo off
setlocal enabledelayedexpansion
echo ============================================================
echo AMIS - Intelligent Attendance Management System Setup
echo ============================================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.11 or 3.12 from https://www.python.org/
    exit /b 1
)

python --version

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        exit /b 1
    )
) else (
    echo [1/4] Existing .venv detected.
)

echo [2/4] Installing dependencies from requirements.txt ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed. Review pip output above.
    exit /b 1
)

echo [3/4] Downloading pretrained OpenCV Zoo YuNet and SFace ONNX models ...
".venv\Scripts\python.exe" -c "import config; config.ensure_directories(); from utils.helpers import ensure_models_available; res = ensure_models_available(); print(res); failed = [k for k, (ok, _) in res.items() if not ok]; exit(1 if failed else 0)"
if errorlevel 1 (
    echo [WARNING] Model download failed. Check your internet connection or firewall.
    echo Manual Setup Instructions:
    echo   1. Download face_detection_yunet_2023mar.onnx from:
    echo      https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
    echo   2. Download face_recognition_sface_2021dec.onnx from:
    echo      https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
    echo   3. Place both files inside the models\ directory.
)

echo [4/4] Initializing SQLite database and verifying imports ...
".venv\Scripts\python.exe" -c "from modules.database import DatabaseManager; import cv2, streamlit, scipy, pandas; db = DatabaseManager(); print('Database initialized at:', db.db_path)"
if errorlevel 1 (
    echo [ERROR] Verification failed.
    exit /b 1
)

echo ============================================================
echo Setup complete! Run run.bat to launch the Streamlit app.
echo ============================================================
endlocal
