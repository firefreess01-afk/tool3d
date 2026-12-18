@echo off
title stl-tex-harness Control Panel
cd /d "%~dp0"
echo ============================================================
echo   stl-tex-harness - Studio Control Panel [Metashape + Blender]
echo   Mo trinh duyet tai: http://127.0.0.1:8765
echo ============================================================
"%~dp0.venv\Scripts\python.exe" "%~dp0app_ui.py" --port 8765
if errorlevel 1 pause
