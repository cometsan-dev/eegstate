. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "action_cues"
Write-Host "== Forehead action recording for wai (about 12 min). Press SPACE in the window to start. ==" -ForegroundColor Cyan
Run $Py tools/action_cues.py --person wai @args
$last = Get-ChildItem (Join-Path $Root "data") -Filter "act_*_wai_eeg.csv" | Sort-Object LastWriteTime | Select-Object -Last 1
if ($last) {
    $prefix = "data/" + ($last.Name -replace "_eeg\.csv$", "")
    Write-Host "== Analyze: $prefix ==" -ForegroundColor Cyan
    Run $Py tools/action_analyze.py $prefix
}
Write-Host "ACTIONS_DONE" -ForegroundColor Green
Stop-Log
Read-Host "Press Enter to close"
