. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "direction_cues"
Write-Host "== Direction recording for wai (about 9 min). Press SPACE in the window to start. ==" -ForegroundColor Cyan
Run $Py tools/direction_cues.py --person wai
$last = Get-ChildItem (Join-Path $Root "data") -Filter "dir_*_wai_eeg.csv" | Where-Object { $_.Name -notlike "dir_all_*" } | Sort-Object LastWriteTime | Select-Object -Last 1
if ($last) {
    $prefix = "data/" + ($last.Name -replace "_eeg\.csv$", "")
    Write-Host "== Analyze this session: $prefix ==" -ForegroundColor Cyan
    Run $Py tools/direction_analyze.py $prefix
}
Write-Host "== Merge all wai sessions -> data/dir_all_wai and analyze ==" -ForegroundColor Cyan
Run $Py tools/merge_dirs.py --person wai
Run $Py tools/direction_analyze.py data/dir_all_wai
Write-Host "RECORD_DONE" -ForegroundColor Green
Stop-Log
Read-Host "Press Enter to close"
