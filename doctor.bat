@echo off
title stl-tex-harness - Kiem tra suc khoe moi truong
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [FAIL] Chua co .venv cua project -^> chay SETUP_MAY_MOI.bat
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0doctor.py" %*
pause
