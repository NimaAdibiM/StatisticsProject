@echo off
setlocal
cd /d "%~dp0"
title Statistics Project - Setup

echo ===============================================
echo Statistics Project - First-time setup
echo ===============================================
echo.
echo [1/4] Verify the 5 raw NHANES XPT files...
py -3.13 scripts\verify_data.py
if errorlevel 1 goto :failed

echo.
echo [2/4] Create Python 3.13 environment...
if not exist ".venv\Scripts\python.exe" (
    py -3.13 -m venv .venv
    if errorlevel 1 goto :failed
) else (
    echo Existing .venv will be reused.
)

echo.
echo [3/4] Install Python packages (internet required)...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" scripts\check_packages.py
if errorlevel 1 goto :failed

echo.
echo [4/4] Prepare local Git repository...
if not exist ".git" (
    git init -b main
    if errorlevel 1 goto :failed
) else (
    echo Existing local Git repository will be reused.
)

git check-ignore -q "data/raw/DEMO_L.xpt"
if errorlevel 1 (
    echo ERROR: raw files are not ignored by Git.
    goto :failed
)

echo.
echo ===============================================
echo SUCCESS: Local project environment is ready.
echo No GitHub repository, commits, or analyses created.
echo Next: Open StatisticsProject folder in VS Code.
echo ===============================================
pause
exit /b 0

:failed
echo.
echo SETUP FAILED. Please send a screenshot of this window.
echo Nothing has been uploaded to GitHub.
pause
exit /b 1
