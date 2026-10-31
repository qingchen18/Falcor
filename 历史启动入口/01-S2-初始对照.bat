@echo off
setlocal
call "%~dp0..\tools\start-hrender.bat" -Estimate Control %*
exit /b %ERRORLEVEL%
