# AI Game Asset Studio - one-time setup (Windows 10/11, NVIDIA GPU). Safe to re-run: finished steps are skipped.
#
#   .\setup.ps1                 Studio: Python env, models (~7 GB), web UI. Runs on the PyTorch backend, no Docker.
#   .\setup.ps1 -Full           + NVIDIA serving stack in Docker: TensorRT U-Net engine on Triton (~1.6x faster images)
#   .\setup.ps1 -Full -WithLLM  + local LLM (Qwen3-4B on TensorRT-LLM): prompt enhancer, item cards, guardrails
#   .\setup.ps1 -Monitoring     + Prometheus + Grafana (portable, inside tools\) for the GPU dashboard
#   -Yes                        do not ask before large downloads
#
# Everything is installed inside this folder (tools\, .venv\, models\, .cache\). Nothing is added to PATH.
# Requirements: NVIDIA driver 580+ (CUDA 13), RTX 20-series or newer with 8 GB+ VRAM, Node.js 20+ (for the web UI),
# ~25 GB free disk (studio) / ~110 GB (-Full -WithLLM: containers + engines). -Full needs Docker Desktop (WSL 2 backend).
param([switch]$Full, [switch]$WithLLM, [switch]$Monitoring, [switch]$Yes)
$ErrorActionPreference = 'Stop'
$R = $PSScriptRoot; Set-Location $R
. "$R\env.ps1"
$PY = "$R\.venv\Scripts\python.exe"
$TRITON_IMAGE = 'nvcr.io/nvidia/tritonserver:26.11-py3'
$TRTLLM_IMAGE = 'nvcr.io/nvidia/tritonserver:26.07-trtllm-python-py3'
$DCGM_IMAGE = 'nvcr.io/nvidia/k8s/dcgm-exporter:4.5.2-4.8.1-ubuntu22.04'

function Step($t) { Write-Host "`n== $t" -ForegroundColor Cyan }
function Ok($t) { Write-Host "   ok  $t" -ForegroundColor Green }
function Fail($t) { Write-Host "   !!  $t" -ForegroundColor Red; exit 1 }
function Confirm-Download($what) {
    if ($Yes) { return }
    $a = Read-Host "   Download $what now? [Y/n]"
    if ($a -match '^[nN]') { Fail "cancelled: re-run when ready (add -Yes to skip this question)" }
}
function Invoke-Native([scriptblock]$b, $what) {
    $ErrorActionPreference = 'Continue'; & $b; $code = $LASTEXITCODE; $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { Fail "$what failed (exit $code)" }
}

# ---------------------------------------------------------------- 1. checks
Step "Checking the PC"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Fail "nvidia-smi not found: install the NVIDIA driver (580 or newer)" }
$gpu = (nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits | Select-Object -First 1).Split(',').Trim()
$cudaDrv = [regex]::Match((nvidia-smi | Out-String), 'CUDA (?:UMD )?Version:\s*([\d.]+)').Groups[1].Value   # "CUDA Version" (older) / "CUDA UMD Version" (newer drivers)
$vramGB = [math]::Round([int]$gpu[1] / 1024, 1); $cc = [double]$gpu[2]
Ok "$($gpu[0]), $vramGB GB VRAM, compute $($gpu[2]), driver $($gpu[3]) (CUDA $cudaDrv)"
if (-not $cudaDrv) { Write-Warning "could not read the driver's CUDA version from nvidia-smi; continuing (PyTorch is checked below)" }
elseif ([version]$cudaDrv -lt [version]'13.0') { Fail "driver supports CUDA $cudaDrv; PyTorch 2.15 needs CUDA 13 (driver 580+). Update the NVIDIA driver." }
if ($cc -lt 7.5) { Fail "compute capability ${cc}: CUDA 13 needs an RTX 20-series (Turing) or newer GPU" }
if ($vramGB -lt 7.5) { Fail "${vramGB} GB VRAM: SDXL needs at least 8 GB" }
$vprof = if ($vramGB -ge 15) { 'high' } elseif ($vramGB -ge 11.5) { 'medium' } else { 'low' }
Ok "VRAM profile: $vprof (VRAM_PROFILE in .env overrides it)"
if ($vprof -eq 'low' -and $Full) { Write-Warning "8-11 GB VRAM: the Triton/TensorRT stack and the local LLM do not fit next to SDXL; -Full is skipped." ; $Full = $false; $WithLLM = $false }
$freeGB = [math]::Round((Get-PSDrive ((Split-Path $R -Qualifier).TrimEnd(':'))).Free / 1GB)
$needGB = if ($Full -and $WithLLM) { 110 } elseif ($Full) { 60 } else { 25 }
if ($freeGB -lt $needGB) { Fail "${freeGB} GB free on this drive, about $needGB GB needed" }
Ok "$freeGB GB free disk"
$node = Get-Command node -ErrorAction SilentlyContinue
if (-not $node) { Fail "Node.js not found (needed once to build the web UI). Install Node.js 20 LTS or newer, e.g.: winget install OpenJS.NodeJS.LTS" }
$nodeMajor = [int]((node --version).TrimStart('v').Split('.')[0])
if ($nodeMajor -lt 20) { Fail "Node.js $(node --version) is too old: install 20 or newer" }
Ok "Node.js $(node --version)"

# ---------------------------------------------------------------- 2. Python
Step "Python 3.12 + packages (.venv)"
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    if (-not (Test-Path "$R\tools\uv\uv.exe")) {
        Write-Host "   installing uv (Python package manager by Astral) into tools\uv"
        $env:UV_INSTALL_DIR = "$R\tools\uv"; $env:UV_NO_MODIFY_PATH = '1'
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    }
    $uvExe = "$R\tools\uv\uv.exe"
} else { $uvExe = $uv.Source }
if (-not (Test-Path $PY)) { Invoke-Native { & $uvExe venv --python 3.12 "$R\.venv" } "creating .venv" }
Invoke-Native { & $uvExe pip install --python $PY -r "$R\requirements.txt" --index-strategy unsafe-best-match `
    --extra-index-url https://download.pytorch.org/whl/cu134 } "installing packages"
$t = & $PY -c "import torch; print(torch.__version__, torch.cuda.is_available())"
if ($t -notmatch 'True') { Fail "PyTorch cannot see the GPU ($t)" }
Ok "PyTorch $t"

# ---------------------------------------------------------------- 3. settings
Step "Settings (.env)"
if (-not (Test-Path "$R\.env")) { Copy-Item "$R\.env.example" "$R\.env"; Ok "created .env from .env.example (edit it to change settings)" }
else { Ok ".env exists (kept)" }

# ---------------------------------------------------------------- 4. models
Step "Models"
& $PY "$R\scripts\download_models.py" --list $(if ($WithLLM) { '--llm' })
$missing = (& $PY -c "import sys; sys.path.insert(0, r'$R'); from backend.app.settings import MODELS_DIR as M; print(int(not (M/'sdxl-base-1.0'/'unet'/'diffusion_pytorch_model.fp16.safetensors').exists()))")
if ($missing -eq '1') { Confirm-Download "the image models (~7.1 GB)" }
if ($WithLLM -and -not (Test-Path "$R\models\llm\Qwen3-4B-Instruct-2507\model-00003-of-00003.safetensors")) { Confirm-Download "the LLM (~7.6 GB)" }
Invoke-Native { & $PY "$R\scripts\download_models.py" $(if ($WithLLM) { '--llm' }) } "model download"

# ---------------------------------------------------------------- 5. web UI
Step "Web UI"
Push-Location "$R\frontend"
Invoke-Native { npm ci --no-audit --no-fund } "npm ci"
Invoke-Native { npm run build } "UI build"
Pop-Location
Ok "built frontend\dist"

# ---------------------------------------------------------------- 6. NVIDIA serving stack (optional)
if ($Full) {
    Step "NVIDIA stack (Docker): Triton + TensorRT"
    $ErrorActionPreference = 'Continue'; docker info *> $null; $dockerOk = $LASTEXITCODE -eq 0; $ErrorActionPreference = 'Stop'
    if (-not $dockerOk) { Fail "Docker is not running. Install Docker Desktop (WSL 2 backend), start it, then re-run: .\setup.ps1 -Full" }
    $images = @($TRITON_IMAGE, $DCGM_IMAGE) + $(if ($WithLLM) { @($TRTLLM_IMAGE) } else { @() })
    $have = docker images --format '{{.Repository}}:{{.Tag}}'
    $pull = @($images | Where-Object { $have -notcontains $_ })
    if ($pull) { Confirm-Download "NVIDIA containers from nvcr.io: $($pull -join ', ') (~27 GB, +42 GB with the LLM image)"
        foreach ($i in $pull) { Invoke-Native { docker pull $i } "docker pull $i" } }
    Ok "containers present"
    $mount = "${R}:/work"
    if (-not (Test-Path "$R\models\onnx\unet_mixed\model.onnx")) {
        Write-Host "   exporting the SDXL U-Net to ONNX (FP16 with FP32 normalisation layers, ~5 GB, a few minutes)"
        Invoke-Native { & $PY "$R\backend\trt\export_unet.py" } "ONNX export"
    }
    if (-not (Test-Path "$R\serving\model_repository\unet_fp16\1\model.plan")) {
        $mb = if ($vramGB -ge 15) { 8 } else { 4 }
        Write-Host "   building the TensorRT FP16 engine for this GPU (batch up to $mb, 10-30 minutes)"
        Invoke-Native { docker run --rm --gpus all -e MAX_BATCH=$mb -v $mount $TRITON_IMAGE bash /work/backend/trt/build_engine.sh unet_mixed unet_fp16 } "TensorRT engine build"
    }
    Ok "TensorRT engine: serving\model_repository\unet_fp16\1\model.plan"
    if ($WithLLM) {
        Step "Local LLM: TensorRT-LLM engine"
        if (-not (Get-ChildItem "$R\models\llm" -Directory -Filter 'qwen3-4b-*-engine' -ErrorAction SilentlyContinue)) {
            Write-Host "   quantising Qwen3-4B for this GPU and building the engine (10-20 minutes)"
            Invoke-Native { docker run --rm --gpus all -v $mount $TRTLLM_IMAGE bash /work/backend/llm/build_llm.sh } "LLM engine build"
        }
        Invoke-Native { docker run --rm -v $mount $TRTLLM_IMAGE bash /work/backend/llm/setup_llm_repo.sh } "LLM model repository"
        Ok "LLM engine + serving\llm_repository"
    }
}

# ---------------------------------------------------------------- 7. monitoring (optional)
if ($Monitoring) {
    Step "Monitoring: Prometheus + Grafana (portable)"
    $dl = "$R\tools\dl"; New-Item -ItemType Directory -Force $dl | Out-Null
    $tools = @(
        @{ name = 'prometheus.exe'; url = 'https://github.com/prometheus/prometheus/releases/download/v3.17.0/prometheus-3.17.0.windows-amd64.zip'; zip = 'prom.zip' },
        @{ name = 'grafana.exe'; url = 'https://dl.grafana.com/oss/release/grafana-13.4.0.windows-amd64.zip'; zip = 'graf.zip' })
    foreach ($t in $tools) {
        if (Get-ChildItem "$R\tools" -Recurse -Filter $t.name -ErrorAction SilentlyContinue | Select-Object -First 1) { Ok "$($t.name) present"; continue }
        if (-not (Test-Path "$dl\$($t.zip)")) { Invoke-WebRequest $t.url -OutFile "$dl\$($t.zip)" -UseBasicParsing }
        Expand-Archive "$dl\$($t.zip)" -DestinationPath "$R\tools" -Force
        Ok "$($t.name) installed"
    }
}

Step "Done"
Write-Host "   Start the studio:  .\start.ps1      then open http://127.0.0.1:8000"
if (-not $Full) { Write-Host "   (PyTorch backend. For the TensorRT/Triton stack and the local LLM: .\setup.ps1 -Full -WithLLM)" }
