@echo off
title stl-tex-harness - Dong goi sang may moi
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0pack_for_new_machine.ps1" %*
pause
