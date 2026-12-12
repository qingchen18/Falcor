@echo off
setlocal
rem SS-LPM Game GI with visible receiver connections. Use -Scene Default for the bundled water scene.
call "%~dp0tools\start-hrender.bat" -GameGI %*
exit /b %ERRORLEVEL%
