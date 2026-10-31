@echo off
setlocal
call "%~dp0..\tools\start-hrender.bat" -Estimate Stage1Budget %*
exit /b %ERRORLEVEL%
