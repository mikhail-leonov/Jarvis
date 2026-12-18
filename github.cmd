@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

:: ---- project-specific staging ----
git add -A *.* 2>nul

:: hand off to the shared workflow in the parent dir (runs in THIS repo's dir)
call "%~dp0..\start-github.cmd"
endlocal & exit /b %errorlevel%