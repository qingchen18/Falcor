@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\run-sspm-game.ps1" -Estimate ViewQuality %*
if errorlevel 1 pause
endlocal
