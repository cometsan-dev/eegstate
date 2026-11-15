. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "gyro_look_test"
Write-Host "== Dry run with preset 'wai' (nothing is sent to Minecraft) ==" -ForegroundColor Cyan
Write-Host "Keep your head still for 2 s, then do not clench for 8 s."
Run $Py tools/gyro_look.py --preset wai
Write-Host "TEST_DONE" -ForegroundColor Green
Stop-Log
Read-Host "Press Enter to close"
