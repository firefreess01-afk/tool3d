@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
title stl-tex-harness - Dong bo giua cac may
cd /d "%~dp0"
where git >nul 2>nul || (echo [LOI] Chua cai Git -^> 0.cai_dat_may_moi.bat & pause & exit /b 1)
git remote get-url origin >nul 2>nul || (
    echo [LOI] Repo chua co remote. Tao repo private tren GitHub/GitLab roi chay:
    echo        git remote add origin ^<url^>
    echo        git push -u origin main
    pause & exit /b 1
)
echo ============================================================
echo   1 = DEN MAY NAY   : lay code moi nhat ve (pull) + kiem tra moi truong
echo   2 = ROI MAY NAY   : luu thay doi (commit) + day len (push)
echo ============================================================
choice /C 12 /M "Chon"
if errorlevel 2 goto :leave

:arrive
echo.
git status --porcelain | findstr . >nul && (
    echo [CANH BAO] May nay co thay doi chua commit:
    git status --short
    echo Hay chon 2 de luu truoc, hoac tu xu ly roi chay lai.
    pause & exit /b 1
)
for /f %%H in ('git rev-parse HEAD') do set "OLD=%%H"
git pull --ff-only || (echo [LOI] Khong pull thang duoc - co the 2 may cung sua. Xem: git status & pause & exit /b 1)
git diff --quiet !OLD! HEAD -- requirements.lock.txt tools/Batch_AI_Background_Remover_v4.0/requirements.lock.txt || (
    echo.
    echo [!] Thu vien da thay doi -^> cap nhat moi truong:
    call "%~dp00.cai_dat_may_moi.bat"
)
echo.
echo ---- NOW.md (dang lam gi / buoc tiep theo) ----
if exist NOW.md type NOW.md
echo.
if exist ".venv\Scripts\python.exe" "%~dp0.venv\Scripts\python.exe" "%~dp0doctor.py" --quick
pause & exit /b 0

:leave
echo.
git status --short
git status --porcelain | findstr . >nul || (echo Khong co gi thay doi.& goto :push)
echo.
echo Nho cap nhat NOW.md (dang lam gi, buoc tiep theo) truoc khi luu.
set "MSG="
set /p "MSG=Mo ta ngan thay doi (Enter = 'wip'): "
if "!MSG!"=="" set "MSG=wip"
git add -A
git commit -m "!MSG!" || (pause & exit /b 1)
:push
git push || (echo [LOI] Push that bai - thu: git pull --rebase roi chay lai & pause & exit /b 1)
echo.
echo [OK] Da day len remote. May khac chi can chay 9.dong_bo_giua_cac_may.bat -^> 1.
pause
