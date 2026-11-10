@echo off
setlocal
set "PAPER_POWERSHELL=%ProgramFiles%\PowerShell\7\pwsh.exe"
if not exist "%PAPER_POWERSHELL%" set "PAPER_POWERSHELL=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
"%PAPER_POWERSHELL%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\run-sspm-paper.ps1" %*
exit /b %ERRORLEVEL%
