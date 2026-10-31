@echo off
setlocal
rem Latest reviewed quality candidate: V2.
call "%~dp0tools\start-hrender.bat" -Estimate ViewQuality %*
exit /b %ERRORLEVEL%
