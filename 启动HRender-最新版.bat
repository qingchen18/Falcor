@echo off
setlocal
rem Latest: O256 planar Global.
call "%~dp0tools\start-hrender.bat" -Estimate NearField -Transport Consistent -AdaptiveGuide -SurfaceGlobal -CausticFootprint -ReferenceAlignment -WorldFootprint -EfficientWorld -SurfaceFluxField -DefaultPlanarGlobal %*
exit /b %ERRORLEVEL%
