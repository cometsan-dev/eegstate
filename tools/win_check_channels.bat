@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0win_check_channels.ps1" %*
