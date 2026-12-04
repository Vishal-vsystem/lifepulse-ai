@echo off
title LifePulse-AI Multi-Agent Server (Localhost)
cd /d "%~dp0"
echo Starting LifePulse-AI: Multi-Agent Clinical Triage ^& Emergency Response System...

where python >nul 2>&1
if %errorlevel%==0 (
    python "%~dp0ai_server.py" --open
    goto :end
)

where py >nul 2>&1
if %errorlevel%==0 (
    py -3 "%~dp0ai_server.py" --open
    goto :end
)

where python3 >nul 2>&1
if %errorlevel%==0 (
    python3 "%~dp0ai_server.py" --open
    goto :end
)

echo.
echo [ERROR] Python 3 was not found on this laptop!
echo Please install Python 3 from https://www.python.org/downloads/
echo (Make sure to check "Add Python to PATH" during installation.)
echo.

:end
pause
