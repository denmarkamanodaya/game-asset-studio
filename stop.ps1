# Stop AI Game Asset Studio: only what start.ps1 started (PID files in data\run) and the containers.
# Any leftover process running from this folder (e.g. orphaned Grafana plugins) is stopped too.
param([switch]$KeepTriton)
$R = $PSScriptRoot; $run = "$R\data\run"
foreach ($name in 'backend', 'grafana', 'prometheus', 'nvml_exporter') {
    $f = "$run\$name.pid"
    if (Test-Path $f) {
        $id = Get-Content $f
        if (Get-Process -Id $id -ErrorAction SilentlyContinue) {
            taskkill /PID $id /T /F *> $null        # whole tree: Grafana starts plugin helper processes
            Write-Host "Stopped $name (PID $id)"
        }
        Remove-Item $f
    }
}
if (Test-Path "$R\data\backend.pid") { $id = Get-Content "$R\data\backend.pid"; Stop-Process -Id $id -ErrorAction SilentlyContinue; Remove-Item "$R\data\backend.pid" }
Get-Process | Where-Object { $_.Path -and $_.Path.StartsWith($R, [StringComparison]::OrdinalIgnoreCase) -and $_.Id -ne $PID } |
    ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
if (-not $KeepTriton) {
    docker info *> $null
    if ($LASTEXITCODE -eq 0) { Push-Location "$R\serving"; docker compose stop 2>&1 | Out-Null; Pop-Location; Write-Host "Stopped containers (Triton, LLM, DCGM)" }
}
