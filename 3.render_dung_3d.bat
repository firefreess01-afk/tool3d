@echo off
title [3] LUONG RENDER - Control Panel
cd /d "%~dp0"
echo ============================================================
echo   [3] LUONG RENDER - Dung 3D [Metashape + Blender]
echo   Mo trinh duyet tai: http://127.0.0.1:8765
echo   Chinh tay trong Blender xong -^> 4.render_xuat_lai_sau_blender.bat
echo ============================================================
if not exist ".venv\Scripts\python.exe" (
    echo [FAIL] Chua co .venv cua project -^> chay 0.cai_dat_may_moi.bat truoc.
    pause
    exit /b 1
)
rem Kiem tra nhanh moi truong (~2 s). Co FAIL thi hoi truoc khi mo.
"%~dp0.venv\Scripts\python.exe" "%~dp0doctor.py" --quick
if errorlevel 1 (
    echo.
    choice /C YN /T 15 /D N /M "Co loi moi truong. Van mo Control Panel? (tu chon N sau 15 giay)"
    if errorlevel 2 exit /b 1
)
echo.
"%~dp0.venv\Scripts\python.exe" "%~dp0app_ui.py" --port 8765
if errorlevel 1 pause
