@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" %*
set "code=%errorlevel%"
echo.
pause
exit /b %code%
