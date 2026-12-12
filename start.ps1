# Start AI Game Asset Studio (localhost only). Usage:  .\start.ps1 [-NoTriton] [-NoMonitoring] [-Rebuild]
# Starts only what setup.ps1 installed: Docker services when Docker runs and their engines exist, monitoring when
# Prometheus/Grafana are in tools\. Settings come from .env (see .env.example).
#   UI / API   http://127.0.0.1:8000      Grafana    http://127.0.0.1:3000 (anonymous viewer)
#   Triton     127.0.0.1:8100 (HTTP) / 8101 (gRPC) / 8102 (metrics)   LLM (OpenAI API) http://127.0.0.1:9000   Prometheus http://127.0.0.1:9090
param([switch]$NoTriton, [switch]$NoMonitoring, [switch]$Rebuild)
$ErrorActionPreference = 'Continue'   # native tools (docker, npm) write progress to stderr
$R = $PSScriptRoot; Set-Location $R; . "$R\env.ps1"
$logs = "$R\tools\logs"; $run = "$R\data\run"; New-Item -ItemType Directory -Force $logs, $run, "$R\data\grafana", "$R\data\prometheus", "$logs\grafana" | Out-Null
foreach ($l in Get-Content "$R\.env" -ErrorAction SilentlyContinue) {     # KEY=value  # comment
    if ($l -match '^\s*([A-Z_][A-Z0-9_]*)=(.*)$') {
        $v = ($Matches[2] -replace '(^|\s+)#.*$', '').Trim().Trim('"')
        if ($v) { Set-Item "env:$($Matches[1])" $v }
    }
}

function Test-Running($name) { $f = "$run\$name.pid"; (Test-Path $f) -and (Get-Process -Id (Get-Content $f) -ErrorAction SilentlyContinue) }
function Start-Bg($name, $exe, $argList, $wd = $R) {
    if (Test-Running $name) { Write-Host "  $name already running"; return }
    # Start-Process joins arguments with spaces: quote any that contain one (e.g. a user folder with a space).
    $argList = @($argList | ForEach-Object { if ("$_" -match '\s' -and "$_" -notmatch '^".*"$') { '"' + $_ + '"' } else { $_ } })
    $p = Start-Process $exe -ArgumentList $argList -WorkingDirectory $wd -WindowStyle Hidden `
         -RedirectStandardOutput "$logs\$name.log" -RedirectStandardError "$logs\$name.err.log" -PassThru
    $p.Id | Set-Content "$run\$name.pid"; Write-Host "  $name started (PID $($p.Id))"
}
function Wait-Http($url, $sec) { for ($i = 0; $i -lt $sec; $i++) { try { Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 2 | Out-Null; return $true } catch { Start-Sleep 1 } }; $false }

function Test-Setting($name, $default) { $v = [Environment]::GetEnvironmentVariable($name); if (-not $v) { return $default }; $v -match '^(1|true|yes|on)$' }
$port = if ($env:STUDIO_PORT) { $env:STUDIO_PORT } else { '8000' }
$hostIp = if ($env:STUDIO_HOST) { $env:STUDIO_HOST } else { '127.0.0.1' }
$hasEngine = Test-Path "$R\serving\model_repository\unet_fp16\1\model.plan"
$hasLlm = Test-Path "$R\serving\llm_repository\ensemble"
$wantTriton = (-not $NoTriton) -and (Test-Setting 'USE_TRITON' $true) -and $hasEngine
$wantLlm = (-not $NoTriton) -and (Test-Setting 'LLM_ENABLED' $true) -and $hasLlm -and (-not $env:LLM_BASE_URL -or $env:LLM_BASE_URL -match ':9000/')
if ($wantTriton -or $wantLlm) {
    Write-Host "NVIDIA stack (Docker)..."
    $ErrorActionPreference = 'SilentlyContinue'; docker info *> $null; $dockerOk = $LASTEXITCODE -eq 0; $ErrorActionPreference = 'Continue'
    if (-not $dockerOk) { Write-Warning "Docker Desktop is not running: images use the PyTorch backend. Start Docker, or use -NoTriton." }
    else {
        $svc = @(); if ($wantTriton) { $svc += 'triton'; if (-not $NoMonitoring) { $svc += 'dcgm-exporter' } }; if ($wantLlm) { $svc += 'llm' }
        Push-Location "$R\serving"; docker compose up -d @svc 2>&1 | Out-Null; Pop-Location
        if ($wantTriton) {
            if (Wait-Http "http://127.0.0.1:8100/v2/models/unet_fp16/ready" 120) { Write-Host "  Triton ready (TensorRT U-Net)" }
            else { Write-Warning "Triton not ready after 120 s: docker logs asset-studio-triton" } }
        if ($wantLlm) {
            if (Wait-Http "http://127.0.0.1:9000/v1/models" 180) { Write-Host "  LLM ready (TensorRT-LLM, OpenAI API :9000)" }
            else { Write-Warning "LLM not ready after 180 s: docker logs asset-studio-llm" } }
    }
} elseif (-not $NoTriton -and -not $hasEngine) { Write-Host "PyTorch backend (no TensorRT engine yet: .\setup.ps1 -Full builds one)" }
$prom = Get-ChildItem "$R\tools" -Recurse -Filter prometheus.exe -ErrorAction SilentlyContinue | Select-Object -First 1
$graf = Get-ChildItem "$R\tools" -Recurse -Filter grafana.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $NoMonitoring -and $prom -and $graf) {
    Write-Host "Monitoring..."
    Start-Bg nvml_exporter "$R\.venv\Scripts\python.exe" @("$R\backend\monitoring\nvml_exporter.py")
    Start-Bg prometheus $prom.FullName @("--config.file=$R\monitoring\prometheus.yml", "--storage.tsdb.path=$R\data\prometheus",
        "--web.listen-address=127.0.0.1:9090", "--storage.tsdb.retention.time=15d")
    $env:GF_PATHS_DATA = "$R\data\grafana"; $env:GF_PATHS_LOGS = "$logs\grafana"; $env:GF_PATHS_PROVISIONING = "$R\monitoring\grafana\provisioning"
    $env:ASSET_STUDIO_DASH_DIR = "$R\monitoring\grafana\dashboards"
    $env:GF_SERVER_HTTP_ADDR = "127.0.0.1"; $env:GF_SERVER_HTTP_PORT = "3000"
    $env:GF_AUTH_ANONYMOUS_ENABLED = "true"; $env:GF_AUTH_ANONYMOUS_ORG_ROLE = "Viewer"
    $env:GF_SECURITY_ADMIN_PASSWORD = $env:GRAFANA_ADMIN_PASSWORD; $env:GF_ANALYTICS_REPORTING_ENABLED = "false"
    $env:GF_ANALYTICS_CHECK_FOR_UPDATES = "false"; $env:GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH = "$R\monitoring\grafana\dashboards\asset-studio.json"
    Start-Bg grafana $graf.FullName @("server", "--homepath", (Split-Path (Split-Path $graf.FullName)))
}
Write-Host "Backend..."
if (-not (Test-Path "$R\.venv\Scripts\python.exe")) { Write-Warning "No .venv: run .\setup.ps1 first"; exit 1 }
if ($Rebuild -or -not (Test-Path "$R\frontend\dist\index.html")) { Push-Location "$R\frontend"; npm ci --silent; npm run build; Pop-Location }
Start-Bg backend "$R\.venv\Scripts\python.exe" @('-m', 'uvicorn', 'backend.app.main:app', '--host', $hostIp, '--port', $port)
$url = "http://127.0.0.1:$port"
if (Wait-Http "$url/api/health" 60) { Write-Host "Asset Studio up: $url$(if ($prom -and $graf -and -not $NoMonitoring) { '   Grafana: http://127.0.0.1:3000' })" }
else { Write-Warning "Backend did not answer in 60 s; see $logs\backend.err.log" }
$free = (nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1) -as [int]
if ($free -lt 1500) { Write-Warning "Only $free MiB VRAM free. Close other GPU apps (games, other AI tools) before generating." }
