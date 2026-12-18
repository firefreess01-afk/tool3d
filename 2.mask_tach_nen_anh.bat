@echo off
setlocal
title [2] LUONG MASK - Tach nen anh chup
cd /d "%~dp0"
echo ============================================================
echo   [2] LUONG MASK - Tach nen anh chup (BiRefNet, GPU)
echo   Mo tool mask: chon thu muc anh -^> tao thu muc mask\ ben canh.
echo   Bo qua buoc nay cung duoc: buoc 3 tu tao mask cho tu the thieu.
echo   Tiep theo: 3.render_dung_3d.bat
echo ============================================================
rem Thu muc tool: giong core/auto_mask.py (auto_mask.tool_dir trong config.local.yaml, mac dinh tools\)
set "TOOL=%~dp0tools\Batch_AI_Background_Remover_v4.0"
if exist ".venv\Scripts\python.exe" (
    for /f "delims=" %%D in ('call ".venv\Scripts\python.exe" -c "from core.state import load_config, HARNESS_ROOT; from core import auto_mask as a; print(a.tool_python(a.settings(load_config(HARNESS_ROOT / 'config.yaml')))[1] or '')" 2^>nul') do if not "%%D"=="" set "TOOL=%%D"
)
if not exist "%TOOL%\.venv\Scripts\python.exe" (
    echo [FAIL] Tool mask chua duoc cai: %TOOL%
    echo        -^> chay 0.cai_dat_may_moi.bat, chon 2 = Chi luong MASK.
    pause
    exit /b 1
)
echo Tool mask: %TOOL%
call "%TOOL%\run.bat"
