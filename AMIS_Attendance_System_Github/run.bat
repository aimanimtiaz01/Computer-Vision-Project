@echo off
setlocal
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run setup.bat first.
    exit /b 1
)

call ".venv\Scripts\activate.bat"
echo Launching AMIS - Intelligent Attendance Management System...
streamlit run app.py
endlocal
