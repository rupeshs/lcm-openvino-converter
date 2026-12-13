@echo off
setlocal

if not exist "%~dp0env\Scripts\pythonw.exe" (
    echo Environment not found. Run install.bat first.
    pause
    exit /b 1
)
start "" "%~dp0env\Scripts\pythonw.exe" "%~dp0gui.py"
