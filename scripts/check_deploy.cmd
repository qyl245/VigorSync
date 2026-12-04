@echo off
rem VigorSync deployment health check wrapper.
rem Usage: check_deploy.cmd [-Root path] [-WebData path] [-Json] [-Strict]
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0check_deploy.ps1" %*
set "EXITCODE=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %EXITCODE%
