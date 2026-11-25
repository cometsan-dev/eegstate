param(
    [string]$Person = "wai",
    [switch]$Fresh,
    [switch]$EarsOnly,
    [switch]$Bedrock,
    [string]$Address = ""
)
. "$PSScriptRoot\common.ps1"
if ($Person -ne "wai") {
    # keep this person's transcript under logs\<person> (common.ps1 defaults to logs\wai)
    $LogDir = Join-Path $Root ("logs\" + $Person)
    New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
}
Need-Venv
Start-Log "neuro_play"
Write-Host "== Noha: play Minecraft and train the EEG model (person '$Person') ==" -ForegroundColor Cyan
Write-Host "Turn the Muse on and close the phone app. Muse is connected automatically."
Write-Host "After it connects: do not clench for 8 s (baseline)."
Write-Host "F9 = learn / EEG control, F10 = pause learning, F7 = overlay on/off"
$args2 = @("tools/neuro_play.py", "--person", $Person)
if ($Fresh) { $args2 += "--fresh" }
if ($EarsOnly) { $args2 += "--ears-only" }
if ($Bedrock) { $args2 += "--bedrock" }
if ($Address -ne "") { $args2 += @("--address", $Address) }
Run $Py @args2
Write-Host "neuro_play stopped (exit $LASTEXITCODE)" -ForegroundColor Yellow
Stop-Log
Read-Host "Press Enter to close"
