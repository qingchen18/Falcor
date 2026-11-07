@echo off
setlocal
rem Latest: J512 surface flux field. G remains a comparison preset.
call "%~dp0tools\start-hrender.bat" -Estimate NearField -Transport Consistent -AdaptiveGuide -SurfaceGlobal -CausticFootprint -ReferenceAlignment -WorldFootprint -EfficientWorld -SurfaceFluxField %*
exit /b %ERRORLEVEL%
