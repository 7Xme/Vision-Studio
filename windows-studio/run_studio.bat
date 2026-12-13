@echo off
rem Launch Vision Studio from the windows-studio folder.
cd /d "%~dp0"
py run_studio.py %*
if errorlevel 1 pause
