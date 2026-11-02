@echo off
setlocal
rem Latest: Transport A material/weight consistency, retaining V3 guiding.
call "%~dp0tools\start-hrender.bat" -Estimate NearField -Transport Consistent %*
exit /b %ERRORLEVEL%
