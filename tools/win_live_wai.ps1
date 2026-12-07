. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "live_check"
Write-Host "== Live check for wai. Keep your head still for 2 s, then do not clench for 8 s. Press t in the window to start the test. ==" -ForegroundColor Cyan
Run $Py tools/live_check.py --person wai @args
Write-Host "LIVE_DONE" -ForegroundColor Green
Stop-Log
Read-Host "Press Enter to close"
