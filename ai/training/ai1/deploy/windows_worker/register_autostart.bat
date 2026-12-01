@echo off
rem Jimssak AI worker - start automatically when this Windows user logs on
cd /d "%~dp0"
schtasks /Create /TN "JimssakAIWorker" /TR "\"%~dp0start.bat\"" /SC ONLOGON /RL LIMITED /F
if errorlevel 1 (
  echo [ERROR] Could not register the task.
) else (
  echo Registered: JimssakAIWorker starts at logon. To remove: unregister_autostart.bat
)
pause
