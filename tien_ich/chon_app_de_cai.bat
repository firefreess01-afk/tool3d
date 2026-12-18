@echo off
rem Panel tick tung app de cai (thay cho 0.cai_dat_may_moi.bat khi chi muon cai/sua 1-2 app)
title Tien ich - Chon app de cai
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\install_apps.ps1"
