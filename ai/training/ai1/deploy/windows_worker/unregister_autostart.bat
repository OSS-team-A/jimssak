@echo off
rem Jimssak AI worker - remove automatic start
schtasks /Delete /TN "JimssakAIWorker" /F
pause
