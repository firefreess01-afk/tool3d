@echo off
chcp 65001 >nul
title [4] LUONG RENDER - Xuat lai sau khi chinh tay trong Blender
cd /d "%~dp0"
echo ====================================================================
echo  [4] XUAT LAI HANG LOAT CAC HIEN VAT DA CHINH TAY (*_polish.blend)
echo ====================================================================
if not exist ".venv\Scripts\python.exe" (
    echo [FAIL] Chua co .venv cua project -^> chay 0.cai_dat_may_moi.bat truoc.
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -m core.blender_polish reexport-batch "%~dp0"
echo.
if %ERRORLEVEL% NEQ 0 (
  echo [LOI] Co loi xay ra khi xuat lai hang loat. Kiem tra log phia tren.
) else (
  echo [HOAN TAT] Da cap nhat 8K Master PNG, Web PBR GLB, View OBJ va anh QA 6 goc!
)
pause
