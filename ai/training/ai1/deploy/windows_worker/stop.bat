@echo off
rem Jimssak AI worker - stop the copy started by the scheduled task (a window you opened yourself: press Ctrl+C there)
schtasks /End /TN "JimssakAIWorker"
pause
