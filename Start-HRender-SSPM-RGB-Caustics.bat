@echo off
setlocal
rem Experimental RGB caustic reconstruction. Opens the mixed-color glass-ring benchmark.
call "%~dp0tools\start-hrender.bat" -Estimate NearField -Transport Consistent -AdaptiveGuide -SurfaceGlobal -CausticFootprint -ReferenceAlignment -WorldFootprint -EfficientWorld -SurfaceFluxField -DefaultPlanarGlobal -RgbCaustics %*
exit /b %ERRORLEVEL%
