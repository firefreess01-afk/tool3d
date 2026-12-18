@echo off
title stl-tex-harness - Cai Dat Moi Truong Python
cd /d "%~dp0"
echo ============================================================
echo   stl-tex-harness - Khoi tao .venv va cai thu vien Python
echo ============================================================
set "PY312=python"
if exist "%ProgramFiles%\Python312\python.exe" set "PY312=%ProgramFiles%\Python312\python.exe"
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY312=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao .venv...
    "%PY312%" -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong tim thay Python 3.12 trong PATH. Hay cai Python 3.12 truoc.
        pause
        exit /b 1
    )
)
echo [2/3] Dang cai dat cac thu vien trong requirements.txt...
"%~dp0.venv\Scripts\python.exe" -m pip install --upgrade pip
set "REQ=requirements.txt"
if exist "requirements.lock.txt" set "REQ=requirements.lock.txt"
"%~dp0.venv\Scripts\python.exe" -m pip install -r %REQ%
if errorlevel 1 (
    echo [LOI] Cai thu vien that bai.
    pause
    exit /b 1
)
echo [3/3] Dang kiem tra toan bo unit tests...
"%~dp0.venv\Scripts\python.exe" -m pytest -q tests/
echo ============================================================
echo   HOAN TAT! Bay gio hay click dup launch_control_panel.bat
echo ============================================================
pause
