@echo off
rem Dong goi zip mang sang may KHONG co mang/git (binh thuong dung git + 9.dong_bo_giua_cac_may.bat)
title Tien ich - Dong goi sang may offline
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\pack_for_new_machine.ps1" %*
pause
