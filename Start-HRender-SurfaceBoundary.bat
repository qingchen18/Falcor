@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\run-sspm-game.ps1" -Estimate SurfaceBoundary %*
if errorlevel 1 pause
endlocal
