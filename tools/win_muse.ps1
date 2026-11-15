. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "muselsl"
Write-Host "== Muse -> LSL (keep this window open while playing) ==" -ForegroundColor Cyan
Write-Host "Turn the Muse on (LED blinking). Close the Muse phone app."
$muselsl = Join-Path $Root ".venv\Scripts\muselsl.exe"
Run $muselsl list
Run $muselsl stream --retries 3 --acc --gyro
Write-Host "muselsl stopped (exit $LASTEXITCODE)" -ForegroundColor Yellow
Stop-Log
Read-Host "Press Enter to close"
