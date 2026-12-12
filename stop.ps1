# Stop AI Game Asset Studio (only the processes start.ps1 started).
$R = $PSScriptRoot; $pidFile = "$R\data\backend.pid"
if (Test-Path $pidFile) {
    $id = Get-Content $pidFile
    if (Get-Process -Id $id -ErrorAction SilentlyContinue) { Stop-Process -Id $id; Write-Host "Stopped backend (PID $id)" }
    Remove-Item $pidFile
} else { Write-Host "Backend not running" }
