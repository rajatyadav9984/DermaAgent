@echo off
title DermaAgent - AI Skin Screening System
echo ============================================================
echo Starting DermaAgent Server and Opening Web App...
echo ============================================================

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found!
    echo Please make sure you run this script from C:\DermaAgent
    pause
    exit /b 1
)

:: Free up port 5000 if already occupied by a previous process
for /f "tokens=5" %%a in ('netstat -ano -p tcp ^| findstr /R /C:":5000 " ^| findstr LISTENING') do (
    echo [INFO] Stopping previous server instance on port 5000 - PID: %%a...
    taskkill /f /pid %%a >nul 2>&1
)

:: Start Flask Backend Server (Opens browser automatically when server is ready)
".venv\Scripts\python.exe" app.py

pause
