# Start AI Game Asset Studio (localhost only). Usage:  .\start.ps1 [-NoTriton] [-NoMonitoring] [-Rebuild]
#   UI / API   http://127.0.0.1:8000      Grafana    http://127.0.0.1:3000 (anonymous viewer)
#   Triton     127.0.0.1:8100 (HTTP) / 8101 (gRPC) / 8102 (metrics)   LLM (OpenAI API) http://127.0.0.1:9000   Prometheus http://127.0.0.1:9090
param([switch]$NoTriton, [switch]$NoMonitoring, [switch]$Rebuild)
$ErrorActionPreference = 'Continue'   # native tools (docker, npm) write progress to stderr
$R = $PSScriptRoot; Set-Location $R; . "$R\env.ps1"
$logs = "$R\tools\logs"; $run = "$R\data\run"; New-Item -ItemType Directory -Force $logs, $run, "$R\data\grafana", "$R\data\prometheus", "$logs\grafana" | Out-Null
foreach ($l in Get-Content "$R\.env" -ErrorAction SilentlyContinue) { if ($l -match '^\s*([A-Z_]+)=(.*)$') { Set-Item "env:$($Matches[1])" $Matches[2] } }

function Test-Running($name) { $f = "$run\$name.pid"; (Test-Path $f) -and (Get-Process -Id (Get-Content $f) -ErrorAction SilentlyContinue) }
function Start-Bg($name, $exe, $argList, $wd = $R) {
    if (Test-Running $name) { Write-Host "  $name already running"; return }
    # Start-Process joins arguments with spaces: quote any that contain one (the project path has "Denmark Daya").
    $argList = @($argList | ForEach-Object { if ("$_" -match '\s' -and "$_" -notmatch '^".*"$') { '"' + $_ + '"' } else { $_ } })
    $p = Start-Process $exe -ArgumentList $argList -WorkingDirectory $wd -WindowStyle Hidden `
         -RedirectStandardOutput "$logs\$name.log" -RedirectStandardError "$logs\$name.err.log" -PassThru
    $p.Id | Set-Content "$run\$name.pid"; Write-Host "  $name started (PID $($p.Id))"
}
function Wait-Http($url, $sec) { for ($i = 0; $i -lt $sec; $i++) { try { Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 2 | Out-Null; return $true } catch { Start-Sleep 1 } }; $false }

if (-not $NoTriton) {
    Write-Host "Triton (Docker)..."
    docker info *> $null
    if ($LASTEXITCODE -ne 0) { Write-Warning "Docker Desktop is not running: start it, or use -NoTriton (PyTorch backend only)." }
    else {
        Push-Location "$R\serving"; docker compose up -d 2>&1 | Out-Null; Pop-Location
        if (Wait-Http "http://127.0.0.1:8100/v2/models/unet_fp16/ready" 120) { Write-Host "  Triton ready (unet_fp16)" }
        else { Write-Warning "Triton not ready after 120 s: docker logs asset-studio-triton" }
        if (Wait-Http "http://127.0.0.1:9000/v1/models" 180) { Write-Host "  LLM ready (Qwen3-4B NVFP4, OpenAI API :9000)" }
        else { Write-Warning "LLM not ready after 180 s: docker logs asset-studio-llm" }
    }
}
if (-not $NoMonitoring) {
    Write-Host "Monitoring..."
    Start-Bg nvml_exporter "$R\.venv\Scripts\python.exe" @("$R\backend\monitoring\nvml_exporter.py")
    $prom = Get-ChildItem "$R\tools" -Recurse -Filter prometheus.exe | Select-Object -First 1
    Start-Bg prometheus $prom.FullName @("--config.file=$R\monitoring\prometheus.yml", "--storage.tsdb.path=$R\data\prometheus",
        "--web.listen-address=127.0.0.1:9090", "--storage.tsdb.retention.time=15d")
    $graf = Get-ChildItem "$R\tools" -Recurse -Filter grafana.exe | Select-Object -First 1
    $env:GF_PATHS_DATA = "$R\data\grafana"; $env:GF_PATHS_LOGS = "$logs\grafana"; $env:GF_PATHS_PROVISIONING = "$R\monitoring\grafana\provisioning"
    $env:ASSET_STUDIO_DASH_DIR = "$R\monitoring\grafana\dashboards"
    $env:GF_SERVER_HTTP_ADDR = "127.0.0.1"; $env:GF_SERVER_HTTP_PORT = "3000"
    $env:GF_AUTH_ANONYMOUS_ENABLED = "true"; $env:GF_AUTH_ANONYMOUS_ORG_ROLE = "Viewer"
    $env:GF_SECURITY_ADMIN_PASSWORD = $env:GRAFANA_ADMIN_PASSWORD; $env:GF_ANALYTICS_REPORTING_ENABLED = "false"
    $env:GF_ANALYTICS_CHECK_FOR_UPDATES = "false"; $env:GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH = "$R\monitoring\grafana\dashboards\asset-studio.json"
    Start-Bg grafana $graf.FullName @("server", "--homepath", (Split-Path (Split-Path $graf.FullName)))
}
Write-Host "Backend..."
if ($Rebuild -or -not (Test-Path "$R\frontend\dist\index.html")) { Push-Location "$R\frontend"; npm install --silent; npm run build; Pop-Location }
Start-Bg backend "$R\.venv\Scripts\python.exe" @('-m', 'uvicorn', 'backend.app.main:app', '--host', '127.0.0.1', '--port', '8000')
if (Wait-Http "http://127.0.0.1:8000/api/health" 60) { Write-Host "Asset Studio up: http://127.0.0.1:8000   Grafana: http://127.0.0.1:3000" }
else { Write-Warning "Backend did not answer in 60 s; see $logs\backend.err.log" }
$free = (nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -as [int]
if ($free -lt 1500) { Write-Warning "Only $free MiB VRAM free (expected ~3.4 GB with Triton + LLM loaded). Stop Strata / LM Studio / ComfyUI before generating." }
