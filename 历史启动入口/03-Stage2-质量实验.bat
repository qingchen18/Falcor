@echo off
setlocal
call "%~dp0..\tools\start-hrender.bat" -Estimate Stage2Quality %*
exit /b %ERRORLEVEL%
