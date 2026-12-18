@echo off
title Scan2Blend
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python is not set up yet. Follow the Setup steps in README.md first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" app\desktop.py --browser
if errorlevel 1 pause
