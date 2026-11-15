. "$PSScriptRoot\common.ps1"
Need-Venv
Start-Log "contact"
Run $Py tools/contact_meter.py --seconds 120
Stop-Log
Read-Host "Press Enter to close"
