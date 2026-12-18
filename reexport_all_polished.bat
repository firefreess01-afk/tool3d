@echo off
chcp 65001 >nul
echo ====================================================================
echo  XUAT LAI HANG LOAT TAT CA HIEN VAT DA CHAM SUA TRONG BLENDER
echo ====================================================================
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m core.blender_polish reexport-batch "%~dp0"
echo.
if %ERRORLEVEL% NEQ 0 (
  echo [LOI] Co loi xay ra khi xuat lai hang loat. Kiem tra log phia tren.
) else (
  echo [HOAN TAT] Da cap nhat 8K Master PNG, Web PBR GLB, View OBJ va anh QA 6 goc!
)
pause
