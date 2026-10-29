@echo off
setlocal
rem Stage 1 candidate. The original control launcher is retained.
call "%~dp0Start-HRender.bat" -Estimate Stage1Budget %*
exit /b %ERRORLEVEL%
