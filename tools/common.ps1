# Shared helpers for the Windows launchers (ASCII only so Windows PowerShell 5.1 reads it without a BOM)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$LogDir = Join-Path $Root "logs\wai"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Py = Join-Path $Root ".venv\Scripts\python.exe"
function Start-Log($name) {
    $script:Log = Join-Path $LogDir ("{0}_{1}.log" -f $name, $Stamp)
    Start-Transcript -Path $script:Log -Append | Out-Null
    Write-Host "log: $script:Log"
}
function Run {
    # run a native command and copy its output (stdout+stderr) into the transcript line by line
    $exe = $args[0]; $rest = @(); if ($args.Count -gt 1) { $rest = $args[1..($args.Count - 1)] }
    & $exe @rest 2>&1 | ForEach-Object { "$_" }
}
function Stop-Log { try { Stop-Transcript | Out-Null } catch {} }
function Need-Venv {
    if (-not (Test-Path $Py)) {
        Write-Host "No .venv yet. Run tools\win_setup.bat first." -ForegroundColor Red
        Stop-Log; Read-Host "Press Enter to close"; exit 1
    }
}
