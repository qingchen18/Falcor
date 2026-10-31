@echo off
setlocal
call "%~dp0..\tools\start-hrender.bat" -Estimate SurfaceBoundary %*
exit /b %ERRORLEVEL%
