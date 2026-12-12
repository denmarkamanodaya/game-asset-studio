"""All user-tunable settings, read from environment variables / the project's .env file (see .env.example).

Every value has a default that works on a single NVIDIA GPU with 16 GB. Nothing here is required."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

try:                                     # .env is optional; real environment variables win
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass


def _s(name: str, default: str) -> str:
    v = os.environ.get(name, "").strip()
    return v if v else default


def _b(name: str, default: bool) -> bool:
    return _s(name, str(default)).lower() in ("1", "true", "yes", "on")


def _f(name: str, default: float) -> float:
    try:
        return float(_s(name, str(default)))
    except ValueError:
        return default


# --- server
HOST = _s("STUDIO_HOST", "127.0.0.1")
PORT = int(_f("STUDIO_PORT", 8000))

# --- models (folder layout: see scripts/download_models.py)
MODELS_DIR = Path(_s("STUDIO_MODELS_DIR", str(ROOT / "models")))
OUTPUTS_DIR = Path(_s("STUDIO_OUTPUTS_DIR", str(ROOT / "outputs")))

# --- GPU memory profile: auto | low (8-11 GB) | medium (12-15 GB) | high (16 GB+)
#   high:   SDXL on the GPU, text encoders swapped in per request, PyTorch batches in chunks of 2
#   medium: same, chunks of 1
#   low:    diffusers model CPU offload (each model moves to the GPU only while it runs), chunks of 1, no Triton
VRAM_PROFILE = _s("VRAM_PROFILE", "auto").lower()


def detect_vram_gib() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 2**30
    except Exception:
        pass
    return None


def vram_profile() -> str:
    if VRAM_PROFILE in ("low", "medium", "high"):
        return VRAM_PROFILE
    gib = detect_vram_gib()
    if gib is None or gib >= 15:         # a "16 GB" card reports ~15.9 GiB
        return "high"
    return "medium" if gib >= 11.5 else "low"


# --- image backends
TRITON_GRPC = _s("TRITON_GRPC_URL", "127.0.0.1:8101")
USE_TRITON = _b("USE_TRITON", True)          # False: always the PyTorch U-Net (no Docker needed)

# --- LLM (any OpenAI-compatible server: the bundled TensorRT-LLM container, LM Studio, Ollama, llama.cpp, vLLM...)
LLM_ENABLED = _b("LLM_ENABLED", True)
LLM_BASE_URL = _s("LLM_BASE_URL", "http://127.0.0.1:9000/v1")
LLM_MODEL = _s("LLM_MODEL", "ensemble")      # "ensemble" = the bundled Triton TensorRT-LLM model
LLM_API_KEY = _s("LLM_API_KEY", "local")
LLM_TIMEOUT = _f("LLM_TIMEOUT", 90)
GUARDRAILS = _b("GUARDRAILS", True)          # NeMo Guardrails input/output rails (needs the LLM)

# --- style defaults shown in the UI
DEFAULT_LORA = _s("DEFAULT_LORA", "ffpx64")  # empty = none; falls back to none if the LoRA is missing
DEFAULT_LORA_SCALE = _f("DEFAULT_LORA_SCALE", 0.6)


def public() -> dict:
    """Non-secret settings, shown in the UI and /api/config."""
    gib = detect_vram_gib()
    return {"vram_profile": vram_profile(), "vram_gib": round(gib, 1) if gib else None, "use_triton": USE_TRITON,
            "llm_enabled": LLM_ENABLED, "llm_base_url": LLM_BASE_URL, "llm_model": LLM_MODEL, "guardrails": GUARDRAILS}
