@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title NHANES Phase 1 Part 1 - Full preparation and review

echo =========================================================
echo  NHANES: Prepare, test, verify, package - ONE RUN
echo =========================================================
echo.
if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Python environment not found in this folder.
    echo Run setup_windows.cmd once, then run this file again.
    goto :failed
)
".venv\Scripts\python.exe" scripts\phase1_delivery.py
if errorlevel 1 goto :failed

echo.
echo SUCCESS. The complete review ZIP path is printed above.
echo Upload that one ZIP to the same ChatGPT conversation.
echo.
pause
exit /b 0

:failed
echo.
echo ERROR: Review the message above. The launcher log is saved under:
echo reports\phase1\launcher_logs\
echo No new successful review package was certified.
echo.
pause
exit /b 1
