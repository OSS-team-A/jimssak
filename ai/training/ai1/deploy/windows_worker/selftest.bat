@echo off
rem Jimssak AI worker - self-test (GPU, files, models, server key). Optional: selftest.bat --video "C:\path\room.mp4"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Run setup.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "%~dp0tools\selftest.py" %*
echo.
pause
