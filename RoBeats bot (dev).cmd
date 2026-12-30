@echo off
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
uv run python -m robeats_cv.app --dev %*
if errorlevel 1 pause
