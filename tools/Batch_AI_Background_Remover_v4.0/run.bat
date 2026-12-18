@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
title Batch AI Background Remover v4.0 - Khoi dong tu dong
cd /d "%~dp0"

echo ======================================================================
echo   BATCH AI BACKGROUND REMOVER v4.0 (High-Performance Multi-Folder)
echo ======================================================================
echo.

set "PY_EXE="

:: 1. Uu tien moi truong .venv cuc bo neu da duoc tao trong thu muc tool
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
    if !errorlevel!==0 (
        set "PY_EXE=%~dp0.venv\Scripts\python.exe"
        goto :check_deps
    )
)

:: 2. Tim Python 3.10-3.13 da cai tren may (uu tien 3.12 on dinh nhat cho AI/GPU; bo qua stub Microsoft Store)
for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    "C:\Python312\python.exe"
    "C:\Python311\python.exe"
    "C:\Python310\python.exe"
    "C:\Python313\python.exe"
    "%ProgramFiles%\Python312\python.exe"
    "%ProgramFiles%\Python311\python.exe"
) do (
    if not defined PY_EXE if exist %%~P (
        "%%~P" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info < (3,14) else 1)" >nul 2>nul
        if !errorlevel!==0 set "PY_EXE=%%~P"
    )
)

:: Thu lenh python trong PATH
if not defined PY_EXE (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        if not defined PY_EXE (
            echo "%%I" | find /i "WindowsApps" >nul
            if errorlevel 1 (
                "%%I" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info < (3,14) else 1)" >nul 2>nul
                if !errorlevel!==0 set "PY_EXE=%%I"
            )
        )
    )
)

:: Thu Windows Python Launcher (py -3)
if defined PY_EXE goto :check_winget
where py >nul 2>nul
if !errorlevel!==0 (
    for /f "delims=" %%I in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do (
        if not defined PY_EXE (
            "%%I" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info < (3,14) else 1)" >nul 2>nul
            if !errorlevel!==0 set "PY_EXE=%%I"
        )
    )
)

:check_winget
:: 3. Neu may moi chua co Python 3.10-3.13, thu tu dong cai dat Python 3.12 qua winget
if not defined PY_EXE (
    echo [WARN] Khong tim thay Python 3.10-3.13 tren may nay.
    where winget >nul 2>nul
    if !errorlevel!==0 (
        echo [*] Dang tu dong cai dat Python 3.12 qua winget... Vui long cho...
        winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
        if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
            set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
        ) else if exist "%ProgramFiles%\Python312\python.exe" (
            set "PY_EXE=%ProgramFiles%\Python312\python.exe"
        ) else if exist "C:\Python312\python.exe" (
            set "PY_EXE=C:\Python312\python.exe"
        )
    )
)

if not defined PY_EXE (
    echo.
    echo [LOI] Khong tim thay Python 3.10+ tren may.
    echo Vui long tai va cai dat Python 3.12 tai: https://www.python.org/downloads/
    echo Nho tick chon "Add python.exe to PATH" khi cai dat, sau do bam lai run.bat.
    echo.
    pause
    exit /b 1
)

:check_deps
echo [OK] Python: "!PY_EXE!"

:: Kiem tra sieu nhanh (~50ms) xem tat ca thu vien bat buoc + toi uu da co san chua
"!PY_EXE!" -c "import importlib.util, sys; pkgs=('customtkinter','PIL','rembg','onnxruntime','cv2','psutil','numpy','rawpy'); sys.exit(0 if all(importlib.util.find_spec(p) for p in pkgs) else 1)" >nul 2>nul
if !errorlevel!==0 (
    goto :check_gpu_upgrade
)

:: 4. LAN CHAY DAU TIEN: Tu dong tao .venv cuc bo va cai dat toan bo thu vien
echo.
echo [*] Phat hien lan chay dau tien hoac thieu thu vien.
echo [*] Dang tu dong thiet lap moi truong va cai dat thu vien...
echo     Qua trinh nay chi chay 1 lan duy nhat, mat khoang 1-3 phut tuy mang.
echo.

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao cuc bo .venv ...
    "!PY_EXE!" -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo [WARN] Khong tao duoc .venv, se cai dat truc tiep vao Python he thong...
    ) else (
        set "PY_EXE=%~dp0.venv\Scripts\python.exe"
    )
) else (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
)

echo [2/3] Dang cap nhat pip va cai dat thu vien tu requirements.txt...
"!PY_EXE!" -m pip install --upgrade pip
"!PY_EXE!" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo.
    echo [LOI] Cai dat thu vien that bai. Vui long kiem tra ket noi mang va thu lai.
    pause
    exit /b 1
)

:check_gpu_upgrade
:: 5. Tu dong do card do hoa roi (NVIDIA / AMD Radeon / Intel Arc) va cai goi GPU phu hop
::    (tu luu dau van tay phan cung vao .gpu_checked, lan sau bo qua trong ~0.1s;
::     neu copy sang may khac hoac doi card man hinh se tu dong nhan dien va cai lai!)
"!PY_EXE!" -m core.gpu_setup

echo.
echo [OK] Moi truong da san sang. Dang mo Batch AI Background Remover v4.0...
echo      Luu y: Lan dau chon 1 Model AI moi, tool se tu tai model ve 1 lan duy nhat.
echo.

"!PY_EXE!" "%~dp0main.py"
set "APP_EXIT=!errorlevel!"

if not "!APP_EXIT!"=="0" (
    echo.
    echo [LOI] Ung dung ket thuc voi ma loi !APP_EXIT!.
    pause
)

exit /b !APP_EXIT!
