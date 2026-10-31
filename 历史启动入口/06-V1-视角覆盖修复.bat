@echo off
setlocal
call "%~dp0..\tools\start-hrender.bat" -Estimate ViewStability %*
exit /b %ERRORLEVEL%
