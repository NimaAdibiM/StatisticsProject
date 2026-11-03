@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Existing Python environment not found in this StatisticsProject folder.
    echo Keep the original .venv from the successful Part 1 execution.
    echo Nothing was installed or changed.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 "scripts\part2_one_click.py"
set "RESULT=%ERRORLEVEL%"
if exist "SEND_THIS_TO_CHATGPT_PART2.zip" (
    explorer.exe /select,"%CD%\SEND_THIS_TO_CHATGPT_PART2.zip"
) else (
    echo ERROR: Output ZIP was not generated. Check the console output.
)
echo.
echo SEND ONLY the highlighted SEND_THIS_TO_CHATGPT_PART2.zip file to ChatGPT.
echo The ZIP may contain a REVIEW_ONLY result or diagnostic FAILED evidence.
pause
exit /b %RESULT%
