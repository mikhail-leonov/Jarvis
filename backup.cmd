@echo off
cd /d "%~dp0"
:: ================================================
:: === PROJECT CONFIG (Edit here) ===
:: ================================================
set "PROJECT_NAME=Jarvis"
set "INCLUDES=jarvis systemd scripts models logs *.sh *.toml *.cmd"

call "%~dp0..\start-backup.cmd" "%PROJECT_NAME%" "%INCLUDES%"
