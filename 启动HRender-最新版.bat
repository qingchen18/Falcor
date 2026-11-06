@echo off
setlocal
rem Latest: G full-capacity caustics and current-frame draw optimization.
call "%~dp0tools\start-hrender.bat" -Estimate NearField -Transport Consistent -AdaptiveGuide -SurfaceGlobal -CausticFootprint -ReferenceAlignment -WorldFootprint -EfficientWorld %*
exit /b %ERRORLEVEL%
