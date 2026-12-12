"""Paths and defaults. Everything lives under the project root."""
from pathlib import Path

from .settings import MODELS_DIR, OUTPUTS_DIR

ROOT = Path(__file__).resolve().parents[2]
MODELS = MODELS_DIR
OUTPUTS = OUTPUTS_DIR
DATA = ROOT / "data"
FRONTEND_DIST = ROOT / "frontend" / "dist"

SDXL_DIR = MODELS / "sdxl-base-1.0"
VAE_FIX_DIR = MODELS / "sdxl-vae-fp16-fix"
DB_PATH = DATA / "library.sqlite"
PALETTES_PATH = DATA / "palettes.json"

for p in (OUTPUTS, DATA):
    p.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sdxl-base-1.0 (diffusers fp16)"
