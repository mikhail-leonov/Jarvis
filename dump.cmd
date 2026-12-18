@echo off
setlocal enabledelayedexpansion

:: Change to the script's own folder so relative paths work
cd /d "%~dp0"

set "OUTPUT=dump.txt"
if exist "%OUTPUT%" del "%OUTPUT%"

:: --- extension exclusions (matched against each file's extension) ---
set "EXCLUDE=.woff2 .png .jpg .jpeg .exe .dll"

:: --- path exclusions (matched against the full path; keep the surrounding backslashes) ---
set "EXCLUDEDIRS=\public\css\bootstrap\ \public\fonts\common\ \public\icons\common\ \public\js\bootstrap\"

call :processDir "jarvis"
call :processDir "systemd"
call :processDir "scripts"
echo Done
exit /b

:processDir
set "DIR=%~1"
if not exist "%DIR%\" (
    echo WARNING: Directory "%DIR%" does not exist. Skipping.
    exit /b
)
for /r "%DIR%" %%F in (*) do (
    call :processFile "%%F"
)
exit /b

:processFile
set "FILE=%~1"

:: skip missing file
if not exist "%FILE%" (
    echo ERROR: File not found - %FILE% >> "%OUTPUT%"
    echo ERROR: File not found - %FILE%
    exit /b
)

:: check extension exclusions
for %%E in (%EXCLUDE%) do (
    if /I "%~x1"=="%%E" exit /b
)

:: check path exclusions
for %%D in (%EXCLUDEDIRS%) do (
    if not "!FILE:%%D=!"=="!FILE!" exit /b
)

echo Next file is: %FILE% >> "%OUTPUT%"
echo -------------------------------------------------------- >> "%OUTPUT%"
type "%FILE%" >> "%OUTPUT%"
echo. >> "%OUTPUT%"
echo -------------------------------------------------------- >> "%OUTPUT%"
echo. >> "%OUTPUT%"
exit /b