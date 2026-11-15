. "$PSScriptRoot\common.ps1"
Start-Log "win_setup"
Write-Host "== Noha Windows setup ==" -ForegroundColor Cyan
$base = $null
foreach ($v in @("3.12", "3.11", "3.10")) {
    & py "-$v" -c "import sys; print(sys.version)" 2>$null
    if ($LASTEXITCODE -eq 0) { $base = @("py", "-$v"); break }
}
if (-not $base) {
    & python -c "import sys; assert (3,10) <= sys.version_info[:2]; print(sys.version)" 2>$null
    if ($LASTEXITCODE -eq 0) { $base = @("python") }
}
if (-not $base) {
    Write-Host "Python 3.10-3.12 not found. Install Python 3.12 from python.org (check 'Add to PATH'), then run this again." -ForegroundColor Red
    Stop-Log; Read-Host "Press Enter to close"; exit 1
}
Write-Host ("python: " + ($base -join " "))
if (-not (Test-Path $Py)) {
    if ($base.Count -gt 1) { & $base[0] $base[1] -m venv .venv } else { & $base[0] -m venv .venv }
}
Run $Py -m pip install -U pip
Run $Py -m pip install -r requirements.txt
Run $Py -m pip install muselsl
Run $Py -m pip install "bitstring<5"
Write-Host "== check ==" -ForegroundColor Cyan
Run $Py -c "import pylsl, PyQt6, pyqtgraph, sklearn, psutil, muselsl; print('imports ok, pylsl', pylsl.__version__)"
Run $Py tests/test_headless.py -q
Run $Py tools/win_compat.py --say "setup done"
Write-Host "SETUP_DONE" -ForegroundColor Green
Stop-Log
Read-Host "Press Enter to close"
