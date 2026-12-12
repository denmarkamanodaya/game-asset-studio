#!/usr/bin/env bash
# AI Game Asset Studio - one-time setup for Linux (EXPERIMENTAL: the Windows scripts are the tested path).
#   ./setup.sh                studio (PyTorch backend): Python env, models (~7 GB), web UI
#   ./setup.sh --full         + TensorRT U-Net engine on Triton (Docker + NVIDIA Container Toolkit)
#   ./setup.sh --full --llm   + local LLM (Qwen3-4B on TensorRT-LLM)
# Needs: NVIDIA driver 580+ (CUDA 13), RTX 20-series or newer with 8 GB+, Node.js 20+, curl.
set -euo pipefail
R="$(cd "$(dirname "$0")" && pwd)"; cd "$R"
FULL=0; LLM=0
for a in "$@"; do case $a in --full) FULL=1;; --llm) LLM=1;; *) echo "unknown option $a"; exit 1;; esac; done
export UV_CACHE_DIR="$R/.cache/uv" UV_PYTHON_INSTALL_DIR="$R/tools/python" UV_PYTHON_PREFERENCE=only-managed HF_HOME="$R/models/hf"
PY="$R/.venv/bin/python"
say() { printf '\n== %s\n' "$*"; }
die() { echo "!! $*"; exit 1; }

say "Checking the PC"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: install the NVIDIA driver (580+)"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader
CUDA=$(nvidia-smi | grep -oE 'CUDA (UMD )?Version: [0-9.]+' | awk '{print $NF}')   # older / newer drivers
if [ -z "$CUDA" ]; then echo "could not read the driver's CUDA version; continuing"
else [ "${CUDA%%.*}" -ge 13 ] || die "driver supports CUDA $CUDA; PyTorch 2.15 needs CUDA 13 (driver 580+)"; fi
command -v node >/dev/null || die "Node.js 20+ is needed to build the web UI"

say "Python 3.12 + packages"
if ! command -v uv >/dev/null && [ ! -x "$R/tools/uv/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$R/tools/uv" UV_NO_MODIFY_PATH=1 sh
fi
UV=$(command -v uv || echo "$R/tools/uv/uv")
[ -x "$PY" ] || "$UV" venv --python 3.12 "$R/.venv"
"$UV" pip install --python "$PY" -r requirements.txt --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu134
"$PY" -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('PyTorch', torch.__version__)"

say "Settings + models"
[ -f .env ] || cp .env.example .env
"$PY" scripts/download_models.py $([ $LLM = 1 ] && echo --llm)

say "Web UI"
(cd frontend && npm ci --no-audit --no-fund && npm run build)

if [ $FULL = 1 ]; then
  say "NVIDIA stack (Docker)"
  docker info >/dev/null 2>&1 || die "Docker is not running (also install the NVIDIA Container Toolkit)"
  T=nvcr.io/nvidia/tritonserver:26.11-py3; L=nvcr.io/nvidia/tritonserver:26.07-trtllm-python-py3
  docker pull $T; docker pull nvcr.io/nvidia/k8s/dcgm-exporter:4.5.2-4.8.1-ubuntu22.04
  [ -f models/onnx/unet_mixed/model.onnx ] || "$PY" backend/trt/export_unet.py
  VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  MB=$([ "$VRAM" -ge 15000 ] && echo 8 || echo 4)
  [ -f serving/model_repository/unet_fp16/1/model.plan ] || \
    docker run --rm --gpus all -e MAX_BATCH=$MB -v "$R:/work" $T bash /work/backend/trt/build_engine.sh unet_mixed unet_fp16
  if [ $LLM = 1 ]; then
    docker pull $L
    ls -d models/llm/qwen3-4b-*-engine >/dev/null 2>&1 || docker run --rm --gpus all -v "$R:/work" $L bash /work/backend/llm/build_llm.sh
    docker run --rm -v "$R:/work" $L bash /work/backend/llm/setup_llm_repo.sh
  fi
fi
say "Done. Start with ./start.sh, then open http://127.0.0.1:8000"
