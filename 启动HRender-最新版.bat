@echo off
setlocal
rem SS-LPM Dual-Facet Screen VCM + 8-Level Emitter Tree + Decoupled Stochastic Direct Filter.
rem Optional: -Scene Shop | Right | Left | Windows | Side | Lintel | Tree | Interior | Default
call "%~dp0tools\start-hrender.bat" -GameGI %*
exit /b %ERRORLEVEL%
