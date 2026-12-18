@echo off
title [0] Cai dat may moi (tu dong)
cd /d "%~dp0"
echo ============================================================
echo   [0] CAI DAT MAY MOI  -  xong thi chay 1.kiem_tra_moi_truong.bat
echo ============================================================
echo   THU TU CAI:
echo   [A] CHUNG         1. Git   2. Python 3.12
echo   [B] LUONG MASK    3. Tool tao mask (BiRefNet + GPU)
echo   [C] LUONG RENDER  4. Thu vien harness (.venv)
echo                     5. Metashape Pro   6. CloudCompare   7. Blender
echo   [D] TUY CHON AI   8. Ollama          9. Model qwen2.5vl:7b (~6 GB)
echo ============================================================
set "EXTRA="
echo.
echo   1 = Ca 2 luong      (buoc 1-7)
echo   2 = Chi luong MASK  (buoc 1-3)
echo   3 = Chi luong RENDER (buoc 1-2, 4-7)
echo.
choice /C 123 /T 30 /D 1 /M "Chon luong cai dat (tu chon 1 sau 30 giay)"
set "FLOW=all"
if errorlevel 3 set "FLOW=render" & goto :ask_ai
if errorlevel 2 set "FLOW=mask" & goto :run
:ask_ai
echo.
echo [TUY CHON] Buoc 8-9: Ollama + model AI local (~6 GB, can GPU ^>= 8 GB VRAM)
echo   Chi can neu muon chay Vision QA offline thay cho Gemini/Claude.
choice /C YN /T 20 /D N /M "Cai them AI local? (tu chon N sau 20 giay)"
if errorlevel 2 goto :run
set "EXTRA=-WithOllama"
:run
echo.
echo Bat dau cai luong: %FLOW%  (se hoi quyen Admin 1 lan)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_apps.ps1" -Auto -Flow %FLOW% %EXTRA% %*
