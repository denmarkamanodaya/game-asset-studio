# AI Game Asset Studio

Local, Windows-native generator for style-consistent pixel-art RPG assets (RTX 5080).
Platform choices: see docs/PLATFORM.md.

## Start / stop

    .\start.ps1            # builds the UI if needed, starts FastAPI on http://127.0.0.1:8000
    .\start.ps1 -Rebuild   # also rebuilds the React UI
    .\stop.ps1             # stops only what start.ps1 started

SDXL needs about 9 GB of VRAM (peak 8.97 GiB for a batch of 4). Stop Strata / LM Studio / ComfyUI first;
`start.ps1` warns when less than 10 GB is free. The model loads on the first Generate (~4 s from disk cache).

## Using it
- **Generate tab:** asset type (character sprite, item/skill icon, seamless map tile, battle backdrop),
  prompt, seed, steps, CFG, sampler, batch of 1–4 variations, then pixel settings (grid 16/32/48,
  palette, max colours, background tolerance, outline). "Re-apply pixel settings" reprocesses the
  saved raw SDXL images without regenerating. "⚠ check background" marks images where little background
  could be removed (usually a frame or a sheet of several subjects).
- **Library tab:** saved assets with their metadata; select several and export a sprite sheet PNG + JSON
  (`outputs/exports/`). The JSON lists each frame's x/y/w/h; in Godot use Nearest filtering and
  AtlasTexture regions or Sprite2D hframes/vframes.

## Layout
- `backend/app/` – FastAPI (`main.py`), SDXL generator, pixel post-processor, templates, palettes, SQLite library, sprite sheets
- `backend/tests/test_pixel.py` – post-processor tests (`.venv\Scripts\python backend\tests\test_pixel.py`)
- `frontend/` – React + Vite UI (`npm run dev` proxies to :8000 for UI work)
- `models/` – SDXL base 1.0 (fp16), SDXL VAE fp16-fix (git-ignored)
- `outputs/YYYY-MM-DD/` – `<id>_raw.png` (SDXL), `<id>_pixel.png` (final), `<id>_preview.png` (nearest-neighbour upscale)
- `data/library.sqlite` – asset metadata (prompt, seed, CFG, steps, sampler, model, LoRA, sizes, timings)
- `data/palettes.json` – fixed palettes (add your own hex lists here)
- `tools/` – Python, Prometheus, Grafana, Nsight Systems (portable), logs
- `/metrics` – Prometheus metrics (generation and post-processing histograms)

## Environment
Every cache (uv, pip, npm, Hugging Face, temp files) stays inside this folder: `. .\env.ps1`.
Secrets go in `.env` (git-ignored; template in `.env.example`).
