. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "check_channels"
Write-Host "== 1) LSL streams (EEG / ACC / GYRO) ==" -ForegroundColor Cyan
Run $Py tools/lsl_streams.py
Write-Host "== 2) EEG quality (10 s, sit still, eyes open) ==" -ForegroundColor Cyan
Run $Py -m eegstate check --source lsl --duration 10 --notch 50
Write-Host "CHECK_DONE" -ForegroundColor Green
Stop-Log
Read-Host "Press Enter to close"
