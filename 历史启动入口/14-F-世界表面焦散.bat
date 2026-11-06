@echo off
setlocal
rem Historical F: preserve the original capacity and reconstruction for comparison.
call "%~dp0..\tools\start-hrender.bat" -Estimate NearField -Transport Consistent -AdaptiveGuide -SurfaceGlobal -CausticFootprint -ReferenceAlignment -WorldFootprint %*
exit /b %ERRORLEVEL%
