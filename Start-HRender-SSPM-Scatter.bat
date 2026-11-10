@echo off
setlocal
rem Experimental native surface flux accumulation. The latest launcher is the O256 control.
call "%~dp0tools\start-hrender.bat" -Estimate NearField -Transport Consistent -AdaptiveGuide -SurfaceGlobal -CausticFootprint -ReferenceAlignment -WorldFootprint -EfficientWorld -SurfaceFluxField -DefaultPlanarGlobal -NativeScatter %*
exit /b %ERRORLEVEL%
