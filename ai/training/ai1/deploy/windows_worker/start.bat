@echo off
rem Jimssak AI worker - start (runs until Ctrl+C; restarts the worker if it stops). Test one job: start.bat --once
cd /d "%~dp0"
title Jimssak AI worker
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Run setup.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "%~dp0tools\run_worker.py" %*
echo.
pause
