# AI Game Asset Studio

Local, Windows-native generator for style-consistent pixel-art RPG assets (RTX 5080).
Platform choices: see docs/PLATFORM.md.

## Study guide
Open http://127.0.0.1:8000/learn/guide/ (or the **Learn** button in the app; or open `docs/guide/index.html`
directly): what we built, why, explained simply, with figures, charts and an interactive temperature/top-p demo,
mapped to the NCA-GENM exam topics.

## Start / stop

    .\start.ps1               # Triton + DCGM (Docker), Prometheus, Grafana, NVML exporter, FastAPI + UI
    .\start.ps1 -NoTriton     # PyTorch backend only (no Docker)
    .\start.ps1 -NoMonitoring # skip Prometheus / Grafana / exporters
    .\start.ps1 -Rebuild      # also rebuild the React UI
    .\stop.ps1                # stop everything start.ps1 started (only those processes) and the containers
    .\stop.ps1 -KeepTriton    # leave the Triton container running

| Service | URL |
|---|---|
| Asset Studio UI + API | http://127.0.0.1:8000 (Prometheus metrics at /metrics) |
| Grafana dashboard | http://127.0.0.1:3000 (anonymous viewer; admin password in `.env`) |
| Prometheus | http://127.0.0.1:9090 |
| Triton HTTP / gRPC / metrics | 127.0.0.1:8100 / 8101 / 8102 |
| DCGM exporter / NVML exporter | 127.0.0.1:9400 / 9401 |
| LLM (Triton + TensorRT-LLM, OpenAI API) | http://127.0.0.1:9000/v1 |

Everything listens on 127.0.0.1 only. Docker Desktop must be running for Triton.
VRAM: LLM 4.5 GB + Triton FP16 U-Net 6.7 GB + PyTorch text encoders/VAE ~1.7 GB peak (see BENCHMARKS.md).
Stop Strata / LM Studio / ComfyUI first.

## LLM features (Phase 3)
- **Game bible:** `data/bible/*.md` (template: `game_bible.md`, marked EXAMPLE: replace with your world). Every `### `
  entry is one search chunk. After editing: `curl -X POST http://127.0.0.1:8000/api/bible/reindex`.
- **Prompt enhancer:** UI panel "LLM prompt enhancer + item card": type a short request ("fire mage"); the app finds
  the matching bible entries, the LLM writes an on-style visual prompt (temperature / top-p sliders), and an item
  card JSON checked against the bible's item rules. Auto-runs on Generate, or "Enhance prompt only".
- **Guardrails:** `backend/guardrails/config/` (NeMo Guardrails): input rails block prompt injection, NSFW,
  real brands/franchises and off-topic requests; output rails check prompts and item cards. Typed prompts also pass
  the input rail when the LLM is up.
- **LLM server:** container `asset-studio-llm`, OpenAI-compatible API at http://127.0.0.1:9000/v1, model `ensemble`.
  Rebuild the engine: `backend/llm/build_llm.sh` then `backend/llm/setup_llm_repo.sh` (both run inside the
  `tritonserver:26.07-trtllm-python-py3` container, see the scripts' headers).
- API: `POST /api/enhance {subject, asset_type, temperature, top_p, item_card}`.

## Style LoRA (Phase 4)
UI: "LoRA style" + weight. LoRAs live in `models/lora/<name>/<name>.safetensors`; `ffpx` is ours (trigger
`ffpx style`, added automatically), `pixel-art-xl` the downloaded stand-in. LoRAs run on the PyTorch U-Net.

Train your own from your game's art:
1. Put art in `data/lora/<name>/raw/`: PNG (any size, e.g. 32×32 sprites on white) + same-name `.txt` caption
   starting with a trigger word (`mygame style, pixel art of a ..., full body character sprite, white background`).
   `backend\lora\make_dataset.py` builds the stand-in set this way.
2. Preprocess on the GPU with DALI (Linux-only, runs in the Triton container):

       docker run --rm --gpus all -v "C:\Users\Denmark Daya\Projects\asset-studio:/work" nvcr.io/nvidia/tritonserver:26.11-py3 `
           python3 /work/backend/lora/dali_preprocess.py /work/data/lora/<name>
3. Free the GPU (`.\stop.ps1`), then train (BF16, AdamW; logs loss/VRAM/time):

       cd backend\lora; ..\..\.venv\Scripts\python train_lora.py <name> --steps 600 --batch 4
   Output: `models/lora/<name>/<name>.safetensors`, logs + plot in `outputs/lora/<name>/`.
4. Compare: `python ab_grid.py <name>` → `outputs/lora/ab/`. Restart with `.\start.ps1`; the LoRA appears in the UI.

## Inference backends (UI: "Inference backend")
- `auto` – Triton FP16 when Triton is up, else PyTorch.
- `pytorch` – diffusers U-Net in PyTorch FP16 (the Triton engine is unloaded to make room).
- `triton-fp16` / `triton-int8` – U-Net as a TensorRT engine on Triton; only one engine is loaded at a time
  (switching takes ~25–40 s while Triton loads the plan).
- Seamless tiles always use PyTorch (circular padding is not in the engines).

## Rebuilding the TensorRT engines
    .venv\Scripts\python backend\trt\export_unet.py          # ONNX, FP32 norm islands -> models\onnx\unet_mixed
    docker run --rm --gpus all -v "C:\Users\Denmark Daya\Projects\asset-studio:/work" nvcr.io/nvidia/tritonserver:26.11-py3 `
        bash /work/backend/trt/build_engine.sh unet_mixed unet_fp16
    .venv\Scripts\python backend\trt\quantize_int8.py         # ModelOpt calibration (checkpoint with amax values)
    .venv\Scripts\python backend\trt\insert_qdq.py            # Q/DQ ONNX -> models\onnx\unet_int8
    docker run ... build_engine.sh unet_int8 unet_int8
    .venv\Scripts\python backend\trt\verify_engine.py unet_fp16   # compare with PyTorch (Triton running)
Benchmarks: `backend\bench\benchmark.py`, `backend\bench\perf_analyzer.sh`, `backend\bench\nsys_capture.ps1` (see BENCHMARKS.md).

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
- `backend/trt/` – ONNX export, INT8 quantisation (ModelOpt + Q/DQ insertion), engine build, verification, debug scripts
- `backend/bench/` – benchmark, perf_analyzer and Nsight scripts
- `backend/monitoring/nvml_exporter.py` – Windows NVML → Prometheus exporter
- `backend/app/llm.py`, `rag.py` – prompt enhancer, item cards, retrieval; `backend/guardrails/` – rails config
- `backend/lora/` – dataset builder, DALI preprocessing, LoRA trainer, A/B grid
- `backend/llm/` – TensorRT-LLM engine build, Triton LLM repository setup, server entrypoint
- `data/bible/` – game bible (RAG source); `data/llm_calib/` – NVFP4 calibration texts
- `serving/` – `docker-compose.yml` (Triton, LLM, DCGM exporter) and the Triton `model_repository/` (engines git-ignored)
- `monitoring/` – Prometheus config, Grafana provisioning and dashboard

## Environment
Every cache (uv, pip, npm, Hugging Face, temp files) stays inside this folder: `. .\env.ps1`.
Secrets go in `.env` (git-ignored; template in `.env.example`).
