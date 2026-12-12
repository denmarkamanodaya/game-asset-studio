# Start AI Game Asset Studio (localhost only). Usage:  .\start.ps1   then open http://127.0.0.1:8000
param([int]$Port = 8000, [switch]$Rebuild)
$ErrorActionPreference = 'Stop'
$R = $PSScriptRoot; Set-Location $R; . "$R\env.ps1"
$pidFile = "$R\data\backend.pid"; $log = "$R\tools\logs\backend.log"
New-Item -ItemType Directory -Force "$R\tools\logs" | Out-Null

if ((Test-Path $pidFile) -and (Get-Process -Id (Get-Content $pidFile) -ErrorAction SilentlyContinue)) {
    Write-Host "Backend already running (PID $(Get-Content $pidFile)) at http://127.0.0.1:$Port"; return
}
if ($Rebuild -or -not (Test-Path "$R\frontend\dist\index.html")) {
    Write-Host "Building UI..."; Push-Location "$R\frontend"; npm install --silent; npm run build; Pop-Location
}
$free = (nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -as [int]
if ($free -lt 10000) { Write-Warning "Only $free MiB VRAM free. SDXL needs ~10 GB: stop Strata / LM Studio / ComfyUI first." }

$p = Start-Process "$R\.venv\Scripts\python.exe" -ArgumentList '-m','uvicorn','backend.app.main:app','--host','127.0.0.1','--port',$Port `
     -WorkingDirectory $R -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
$p.Id | Set-Content $pidFile
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep 1
    try { Invoke-RestMethod "http://127.0.0.1:$Port/api/health" | Out-Null; Write-Host "Asset Studio up: http://127.0.0.1:$Port (PID $($p.Id)). Logs: $log"; return } catch {}
}
Write-Warning "Backend did not answer in 30 s; see $log.err"
