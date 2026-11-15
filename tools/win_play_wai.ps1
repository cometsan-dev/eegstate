param([switch]$NoDir, [switch]$NoCalib)
. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "gyro_look_send"
Write-Host "== Noha: Minecraft control with preset 'wai' ==" -ForegroundColor Cyan
Write-Host "Keep your head still for 2 s, then do not clench for 8 s."
$args2 = @("tools/gyro_look.py", "--send", "--preset", "wai")
if ($NoDir) {
    # no direction model: use the focus gauge for W instead (calibrate once if not yet)
    $args2 += "--no-dir"
    $pr = Get-Content (Join-Path $Root "data\presets\wai.json") -Raw -Encoding UTF8 | ConvertFrom-Json
    if (-not $NoCalib -and $null -eq $pr.settings.focus_rest) { $args2 += @("--calib-focus-after", "25") }
}
Run $Py @args2
Write-Host "gyro_look stopped (exit $LASTEXITCODE)" -ForegroundColor Yellow
Stop-Log
Read-Host "Press Enter to close"
