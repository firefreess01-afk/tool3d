@echo off
title [1] Kiem tra moi truong
cd /d "%~dp0"
echo ============================================================
echo   [1] KIEM TRA MOI TRUONG  (Metashape + Blender chay that, ~1 phut)
echo   Het FAIL -^> 2.mask_tach_nen_anh.bat hoac 3.render_dung_3d.bat
echo ============================================================
if not exist ".venv\Scripts\python.exe" (
    echo [FAIL] Chua co .venv cua project -^> chay 0.cai_dat_may_moi.bat
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0doctor.py" %*
pause
