@echo off
setlocal
rem Latest algorithm: V3 current-frame photon guiding.
call "%~dp0tools\start-hrender.bat" -Estimate NearField %*
exit /b %ERRORLEVEL%
