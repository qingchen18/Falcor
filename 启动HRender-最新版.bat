@echo off
setlocal
rem Latest: C indirect Global density on visible receiver surfaces.
call "%~dp0tools\start-hrender.bat" -Estimate NearField -Transport Consistent -AdaptiveGuide -SurfaceGlobal %*
exit /b %ERRORLEVEL%
