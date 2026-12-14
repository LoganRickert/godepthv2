@echo off
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0upload_go_server.ps1" %*
exit /b %ERRORLEVEL%
