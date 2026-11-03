@echo off
setlocal
call "%~dp0..\tools\start-hrender.bat" -Estimate NearField -Transport Consistent %*
exit /b %ERRORLEVEL%
