@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Existing .venv\Scripts\python.exe was not found.
    echo Extract this project into Documents\StatisticsProject where Part 1 already runs.
    echo No installation or preparation has been started.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 "scripts\phase1_part2_delivery.py"
if errorlevel 1 (
    echo ERROR: Part 2 failed. Consult the new descriptive run folder for tests or failure details.
    pause
    exit /b 1
)
echo.
echo Part 2 computation completed. See run_status.json: REVIEW_ONLY is not final H acceptance.
echo The new review ZIP is in reports\phase1\delivery.
echo Tables and interpretation: reports\phase1\descriptive.
echo Figures: figures\phase1\descriptive.
pause
exit /b 0
