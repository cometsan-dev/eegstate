. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "extras"
Write-Host "== Extras viewer (emotion map etc.) for wai. First 15 s: eyes open, keep still. ==" -ForegroundColor Cyan
$jl = Join-Path $LogDir ("extras_{0}.jsonl" -f $Stamp)
Run $Py tools/extras_view.py --log $jl
Write-Host "EXTRAS_DONE" -ForegroundColor Green
Stop-Log
Read-Host "Press Enter to close"
