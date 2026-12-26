@echo off
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -File "ml\run_all_v3_resume.ps1"
pause
