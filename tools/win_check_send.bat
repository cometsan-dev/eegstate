@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0win_check_send.ps1" %*
