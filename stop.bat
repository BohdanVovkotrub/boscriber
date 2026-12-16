@echo off
setlocal
set "SCRIPT=%~dp0scripts\stop.ps1"
if not exist "%SCRIPT%" (
    echo Missing scripts\stop.ps1.
    exit /b 1
)
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%"
exit /b %ERRORLEVEL%
