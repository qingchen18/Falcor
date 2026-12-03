@echo off
setlocal
rem Latest: SS-LPM (Bilateral Scale-Space Line Pyramid) + Planar Global Native Atomics, with live GUI algorithm switcher.
call "%~dp0tools\start-hrender.bat" -Estimate NearField -Transport Consistent -AdaptiveGuide -SurfaceGlobal -CausticFootprint -ReferenceAlignment -WorldFootprint -EfficientWorld -ScaleSpaceLinePyramid %*
exit /b %ERRORLEVEL%
