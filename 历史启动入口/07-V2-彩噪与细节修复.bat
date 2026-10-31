@echo off
setlocal
call "%~dp0..\tools\start-hrender.bat" -Estimate ViewQuality %*
exit /b %ERRORLEVEL%
