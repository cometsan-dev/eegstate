. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "muselsl"
Write-Host "== Muse -> LSL (keep this window open while playing) ==" -ForegroundColor Cyan
Write-Host "Turn the Muse on (LED blinking). Close the Muse phone app."
$muselsl = Join-Path $Root ".venv\Scripts\muselsl.exe"
if ($args.Count -eq 0) { Run $muselsl list }
# extra args go to muselsl stream, e.g. win_muse.bat --address 00:55:DA:B0:D7:C4 (skips the slow list scan)
Run $muselsl stream --retries 3 --acc --gyro @args
Write-Host "muselsl stopped (exit $LASTEXITCODE)" -ForegroundColor Yellow
Stop-Log
Read-Host "Press Enter to close"
