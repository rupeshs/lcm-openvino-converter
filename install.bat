@echo off
setlocal

rem FastSD CPU uses Python 3.11, and Pillow 9.4.0 has no wheels for Python 3.12+.
rem uv downloads this Python automatically if it is not installed.
set "PYTHON_VERSION=3.11"
set "ENV_DIR=%~dp0env"

where uv > nul 2>&1
if errorlevel 1 (
    echo Error: uv not found. Install it with the command below, open a new terminal and try again.
    echo     winget install --id=astral-sh.uv -e
    echo Other install options: https://docs.astral.sh/uv/getting-started/installation/
    goto :failed
)
uv --version

echo Creating Python %PYTHON_VERSION% environment...
uv venv --clear --python %PYTHON_VERSION% "%ENV_DIR%"
if errorlevel 1 (
    echo If access is denied, close the converter window and run install.bat again.
    goto :failed
)

echo Installing packages...
rem The PyTorch index also hosts old copies of some PyPI packages, so uv must look at
rem both indexes to find the exact pinned versions.
uv pip install --python "%ENV_DIR%\Scripts\python.exe" --index-strategy unsafe-best-match -r "%~dp0requirements.lock.txt"
if errorlevel 1 goto :failed

echo.
echo Installation completed. Run start-gui.bat to convert a model.
pause
exit /b 0

:failed
echo.
echo Installation failed.
pause
exit /b 1
