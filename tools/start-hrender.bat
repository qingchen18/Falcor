@echo off
setlocal
rem Shared bootstrap for the latest and numbered historical launchers.
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI\"
set "LAUNCHER=%PROJECT_ROOT%tools\run-sspm-game.ps1"

if not exist "%LAUNCHER%" (
    echo Cannot find the launcher: "%LAUNCHER%"
    pause
    exit /b 1
)
if not exist "%PROJECT_ROOT%build\windows-vs2022\bin\Release\HRenderNew.exe" (
    echo Cannot find the built Release executable. Please build HRenderNew first.
    pause
    exit /b 1
)

set "POWERSHELL_EXE=%ProgramFiles%\PowerShell\7\pwsh.exe"
if not exist "%POWERSHELL_EXE%" set "POWERSHELL_EXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
"%POWERSHELL_EXE%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%LAUNCHER%" %*
set "LAUNCH_RESULT=%ERRORLEVEL%"
if not "%LAUNCH_RESULT%"=="0" (
    echo.
    echo HRenderNew exited with error %LAUNCH_RESULT%.
    pause
)
exit /b %LAUNCH_RESULT%
