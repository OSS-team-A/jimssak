@echo off
rem Jimssak AI worker - install (Python 3.12 venv, PyTorch, packages, self-test)
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\setup.ps1"
echo.
pause
