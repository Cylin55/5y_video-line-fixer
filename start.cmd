@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting... keep this window open. Close it to stop the tool.
".venv\Scripts\python.exe" run.py
pause
