@echo off
setlocal
cd /d "%~dp0"
set "SONG=%~1"
if "%SONG%"=="" set /p "SONG=Drag a song file here (or paste its path) and press Enter: "
set "SONG=%SONG:"=%"
".venv\Scripts\python.exe" build.py "%SONG%"
echo.
pause
