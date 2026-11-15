. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "win_check_send"
Write-Host "Bring Noha's Minecraft to the front within 10 s..." -ForegroundColor Cyan
Run $Py tools/win_compat.py --front
Run $Py tools/win_compat.py --test-spin
Stop-Log
Read-Host "Press Enter to close"
