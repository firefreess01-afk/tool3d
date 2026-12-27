@echo off
title [5] SAO LUU DU AN 3D (Cloud PC -> Google Drive)
cd /d "%~dp0"
echo ============================================================
echo   [5] SAO LUU DU AN 3D - Export Backup (Google Drive)
echo   Tu dong loc file tam; goi [4] giu ca anh goc de sua tiep lau dai
echo ============================================================
if not exist ".venv\Scripts\python.exe" (
    echo [FAIL] Chua co .venv cua project -^> chay 0.cai_dat_may_moi.bat truoc.
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -m core.backup_export --root "%~dp0." --interactive
echo.
pause
