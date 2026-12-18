@echo off
title stl-tex-harness - Setup may moi (tu dong)
cd /d "%~dp0"
echo ============================================================
echo   stl-tex-harness - SETUP MAY MOI
echo ============================================================
echo   THU TU CAI:
echo   [A] CHUNG         1. Python 3.12
echo   [B] LUONG MASK    2. Tool tao mask (BiRefNet + GPU)
echo   [C] LUONG RENDER  3. Thu vien harness (.venv)
echo                     4. Metashape Pro   5. CloudCompare   6. Blender
echo   [D] TUY CHON AI   7. Ollama          8. Model qwen2.5vl:7b (~6 GB)
echo ============================================================
set "EXTRA="
echo.
echo   1 = Ca 2 luong      (buoc 1-6)
echo   2 = Chi luong MASK  (buoc 1-2)
echo   3 = Chi luong RENDER (buoc 1, 3-6)
echo.
choice /C 123 /T 30 /D 1 /M "Chon luong cai dat (tu chon 1 sau 30 giay)"
set "FLOW=all"
if errorlevel 3 set "FLOW=render" & goto :ask_ai
if errorlevel 2 set "FLOW=mask" & goto :run
:ask_ai
echo.
echo [TUY CHON] Buoc 7-8: Ollama + model AI local (~6 GB, can GPU ^>= 8 GB VRAM)
echo   Chi can neu muon chay Vision QA offline thay cho Gemini/Claude.
choice /C YN /T 20 /D N /M "Cai them AI local? (tu chon N sau 20 giay)"
if errorlevel 2 goto :run
set "EXTRA=-WithOllama"
:run
echo.
echo Bat dau cai luong: %FLOW%  (se hoi quyen Admin 1 lan)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_apps.ps1" -Auto -Flow %FLOW% %EXTRA% %*
