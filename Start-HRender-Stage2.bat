@echo off
setlocal
rem Stage 2 quality candidate; previous launchers remain available.
call "%~dp0Start-HRender.bat" -Estimate Stage2Quality %*
exit /b %ERRORLEVEL%
