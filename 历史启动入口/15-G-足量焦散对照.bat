@echo off
setlocal
rem G: full-capacity world caustics, retained as a comparison.
call "%~dp0..\tools\start-hrender.bat" -Estimate NearField -Transport Consistent -AdaptiveGuide -SurfaceGlobal -CausticFootprint -ReferenceAlignment -WorldFootprint -EfficientWorld %*
exit /b %ERRORLEVEL%
