<h1 align="center">game-asset-studio</h1>

<p align="center">
  <b>A free, local pixel-art studio for game developers with an NVIDIA GPU.</b><br/>
  Type "demon king" and get game-ready battle sprites, bosses, overworld sprites, icons, map tiles and backdrops in one
  consistent 16-bit JRPG style. Runs on your own PC: no account, no cloud, no per-image cost.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/denmarkamanodaya/game-asset-studio?color=blue" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20(experimental)-lightgrey" alt="Platform: Windows | Linux (experimental)" />
  <img src="https://img.shields.io/badge/GPU-NVIDIA%208%20GB%2B-76B900?logo=nvidia&logoColor=white" alt="GPU: NVIDIA 8 GB+" />
  <img src="https://img.shields.io/badge/paid%20APIs-none%20required-success" alt="No paid APIs required" />
  <a href="https://github.com/denmarkamanodaya/game-asset-studio/commits/main"><img src="https://img.shields.io/github/last-commit/denmarkamanodaya/game-asset-studio" alt="Last commit" /></a>
  <a href="https://github.com/denmarkamanodaya/game-asset-studio/stargazers"><img src="https://img.shields.io/github/stars/denmarkamanodaya/game-asset-studio?style=social" alt="GitHub stars" /></a>
</p>

<p align="center">
  <img src="docs/img/readme-ui-v1.jpg" width="820" alt="The studio after generating four 128×128 'demon king' boss sprites: settings on the left, the LLM's bible match and guardrail checks on top, the four results with PNG / ×3 / ×4 download buttons" />
</p>

<p align="center">
  <img src="docs/img/readme-battle-v1.png" height="150" alt="64×64 battle sprite: a fire mage with an ember staff" />
  <img src="docs/img/readme-boss-v1.png" height="150" alt="128×128 boss sprite: a demon king" />
  <img src="docs/img/readme-field-v1.png" height="96" alt="32×48 overworld sprite: a hooded mage" />
  <img src="docs/img/readme-icon-v1.png" height="72" alt="32×32 item icon: a red healing potion" />
  <img src="docs/img/readme-backdrop-v1.png" height="150" alt="640×360 battle backdrop: a volcanic cave" />
  <br/>
  <sub>Real output with the included <code>ffpx64</code> style: battle 64×64, boss 128×128, field 32×48, icon 32×32 (shown ×3) and a 640×360 backdrop.</sub>
</p>

---

## Contents

- [What it does](#what-it-does)
- [Requirements](#requirements)
- [Quick start (Windows)](#quick-start-windows)
- [Using the studio](#using-the-studio)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [API](#api)
- [Project layout](#project-layout)
- [Troubleshooting](#troubleshooting)
- [Licences](#licences)
- [Contributing](#contributing)

## What it does

- **Six asset types, sized for a modern pixel-art web game** (640×360 base resolution, scaled ×3 to 1080p):
  battle characters 64×64, bosses 128×128, overworld sprites 32×48, item/skill icons 32×32, seamless map tiles
  32×32 and battle backdrops 640×360. Every type has alternative sizes (16×16 up to 192×192).
- **Real pixel art, not "pixel-looking" art:** SDXL draws at 1024 px; a post-processor removes the background,
  keeps only the main figure, shrinks to an exact pixel grid, reduces to 16–48 colours (SNES-style 15-bit colour),
  removes stray pixels and can add a 1 px outline. Fixed palettes (SNES, PICO-8, your own) are supported.
- **Consistent style:** an included style LoRA (`ffpx64`, trained on 64×64 pixel art) keeps every asset in the same look. Train your
  own from 20–50 pictures of your game's art in ~15 minutes.
- **Your world, not a generic one (optional LLM):** write your game's "bible" (heroes, enemies, elements, item
  rules) as a Markdown file. A local LLM looks up the right entries (RAG) and turns "fire mage" into a detailed
  prompt for *your* fire mage, and writes item cards (stats, price, flavour text) checked against your rules.
  NeMo Guardrails block off-topic or unsafe requests.
- **Game-ready export:** native-size PNG for the engine, ×3/×4 previews, and sprite sheets with a JSON frame map.
- **Fast on NVIDIA hardware (optional):** the SDXL U-Net as a TensorRT engine on Triton Inference Server is
  1.5–1.8× faster than PyTorch; the LLM runs on TensorRT-LLM with 4-bit/8-bit weights chosen for your GPU.
- **Library:** every image keeps its prompt, seed and settings, so you can re-create or re-process it later.

## Requirements

| | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA RTX 20-series or newer, 8 GB VRAM | RTX 40/50-series, 16 GB VRAM |
| Driver | 580 or newer (CUDA 13) | latest |
| OS | Windows 10/11 64-bit (Linux: experimental scripts) | Windows 11 |
| RAM | 16 GB | 32 GB+ |
| Disk | 25 GB (studio) | 110 GB (with the TensorRT + LLM stack) |
| Software | [Node.js](https://nodejs.org) 20+ (to build the UI once) | + [Docker Desktop](https://www.docker.com/products/docker-desktop/) for the NVIDIA stack |

What runs where depends on your GPU's memory (set automatically, override with `VRAM_PROFILE`):

| VRAM | Profile | What you get | Speed (one 1024² image, 30 steps) |
|---|---|---|---|
| 16 GB+ | `high` | everything: TensorRT U-Net, local LLM, style LoRAs, batches of 4 | ~3 s (TensorRT) / ~5 s (PyTorch) on an RTX 5080 |
| 12–15 GB | `medium` | images + LoRAs; LLM via the bundled server or another app | a little slower (batches run one by one) |
| 8–11 GB | `low` | images + LoRAs (models stream from system RAM); LLM only from another PC/app | slower, but works |

## Quick start (Windows)

```powershell
git clone https://github.com/denmarkamanodaya/game-asset-studio.git
cd game-asset-studio
.\setup.ps1        # checks your PC, installs Python + packages, downloads the models (~7 GB), builds the UI
.\start.ps1        # then open http://127.0.0.1:8000
```

`setup.ps1` installs everything **inside the project folder** (`tools\`, `.venv\`, `models\`, `.cache\`) and
changes nothing else on your PC. Re-running it is safe: finished steps are skipped. `.\stop.ps1` stops the studio.

### Optional extras

```powershell
.\setup.ps1 -Full            # + Triton + TensorRT engine for the SDXL U-Net (Docker Desktop, ~27 GB container)
.\setup.ps1 -Full -WithLLM   # + local LLM (Qwen3-4B on TensorRT-LLM) for the prompt enhancer and item cards
.\setup.ps1 -Monitoring      # + Prometheus + Grafana GPU dashboard (http://127.0.0.1:3000)
```

The engines are built **for your GPU** during setup (10–30 minutes each). The LLM format is picked automatically:
NVFP4 on RTX 50-series, FP8 on RTX 40-series, INT4-AWQ on RTX 30-series.

**Already run LM Studio, Ollama or another LLM server?** Skip `-WithLLM` and point the studio at it in `.env`:

```ini
LLM_BASE_URL=http://127.0.0.1:1234/v1   # LM Studio (Ollama: http://127.0.0.1:11434/v1)
LLM_MODEL=qwen3-4b-instruct-2507        # the model id your server shows
```

### Linux (experimental)

`./setup.sh [--full] [--llm]`, `./start.sh`, `./stop.sh`. Same steps as on Windows; `--full` needs Docker with the
NVIDIA Container Toolkit. These scripts have not been tested as much as the Windows ones: reports and fixes welcome.

## Using the studio

1. **Pick an asset type.** The size menu shows the recommended size first; pick another if your game uses a
   different scale.
2. **Describe it** ("fire mage in a red hooded robe", "giant red dragon", "red healing potion"). With the LLM on,
   short requests are expanded from your game bible automatically, or use *Enhance prompt only* to see and edit the
   prompt first.
3. **Choose a style:** `ffpx64` (our 64×64 pixel style) at weight 0.6, `pixel-art-xl`, or none.
4. **Generate** 1–4 variations. Change palette, colours, outline or size and press *Re-apply pixel settings*:
   the raw images are re-processed in milliseconds, no regeneration needed.
5. **Download** the native PNG for your engine (or ×3 / ×4 to look at), or **Save** to the Library and export a
   sprite sheet + JSON.

### Asset types

| Type | Default size | Other sizes | Colours | Notes |
|---|---|---|---|---|
| Battle character | 64×64 | 48, 96 | 24 | full body, transparent background, stands on the bottom edge |
| Boss / big monster | 128×128 | 96, 160, 192 | 32 | |
| Overworld / field sprite | 32×48 | 16×24, 24×32, 48×64 | 16 | small walking figure for maps |
| Item / skill icon | 32×32 | 16, 24, 48, 64 | 16 | |
| Map tile (seamless) | 32×32 | 16, 48, 64 | 16 | wraps on all sides (PyTorch backend) |
| Battle backdrop | 640×360 | 480×270, 256×224 | 48 | 16:9 for web games; 256×224 = SNES screen |

### Using the art in a web game

Draw everything at the base resolution (e.g. 640×360) and scale the whole canvas by a whole number with
nearest-neighbour filtering, so pixels stay sharp:

- **Phaser:** `pixelArt: true` in the game config. **PixiJS:** `TextureStyle.defaultOptions.scaleMode = 'nearest'`.
- **Plain canvas / CSS:** `ctx.imageSmoothingEnabled = false;` and `image-rendering: pixelated;`.
- **Godot:** Project Settings → Rendering → Textures → Default Texture Filter = *Nearest*; stretch mode
  `viewport`, scale mode `integer`.
- Sprite sheets: the exported JSON lists each frame's `x, y, w, h`.

### Your game bible (optional, needs the LLM)

`data/bible/game_bible.md` describes the game world: art style rules, heroes, power sets, items (with stat ranges and
naming rules) and enemies. Each `### ` heading becomes one searchable entry. The included bible is an **example
world** ("Shards of the Ember Crown"); replace it with yours, then click *Re-index* (or
`POST /api/bible/reindex`). Item cards that break the bible's rules are sent back to the LLM once for repair, then
blocked.

### Train your own style (LoRA)

1. Put 20–50 images of your art in `data/lora/<name>/raw/` as PNG, each with a same-name `.txt` caption that starts
   with a trigger word: `mygame style, pixel art of a knight with a blue cape, full body character sprite, white background`.
   No art yet? `backend\lora\make_dataset.py <name> --grid 64` builds a stand-in set from the pixel-art-xl LoRA.
2. Preprocess on the GPU with NVIDIA DALI (runs in the Triton container, from `setup.ps1 -Full`):
   ```powershell
   docker run --rm --gpus all -v "${PWD}:/work" nvcr.io/nvidia/tritonserver:26.11-py3 python3 /work/backend/lora/dali_preprocess.py /work/data/lora/<name>
   ```
3. Stop the studio (`.\stop.ps1`, training needs the whole GPU, ~8 GB) and train (BF16, AdamW, ~11 min on an RTX 5080):
   ```powershell
   cd backend\lora; ..\..\.venv\Scripts\python train_lora.py <name> --steps 600 --batch 4
   ```
4. Compare checkpoints and weights: `python ab_grid.py <name>` writes grids to `outputs/lora/ab/`.
   Start the studio again; the LoRA appears in the style menu.

## Configuration

All settings live in `.env` (created from [`.env.example`](.env.example) by setup) and are optional:

| Setting | Default | What it does |
|---|---|---|
| `STUDIO_HOST`, `STUDIO_PORT` | `127.0.0.1`, `8000` | where the web app listens (there is no login: keep it on 127.0.0.1 unless your network is trusted) |
| `STUDIO_MODELS_DIR`, `STUDIO_OUTPUTS_DIR` | `models/`, `outputs/` | model and image folders |
| `VRAM_PROFILE` | `auto` | `high` / `medium` / `low`, see the table above |
| `USE_TRITON` | `true` | `false` = always PyTorch, never Docker |
| `LLM_ENABLED`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | on, bundled server | any OpenAI-compatible server |
| `GUARDRAILS` | `true` | NeMo Guardrails input/output checks |
| `DEFAULT_LORA`, `DEFAULT_LORA_SCALE` | `ffpx64`, `0.6` | style preselected in the UI |

Prompt templates per asset type are in `backend/app/templates.py`, palettes in `data/palettes.json`.

## How it works

```mermaid
flowchart LR
  U[You: 'fire mage'] --> G1{{Input guardrail}}
  G1 --> RAG[(Game bible<br/>BGE embeddings + Chroma)]
  RAG --> LLM[LLM<br/>TensorRT-LLM or any OpenAI API]
  LLM --> G2{{Output guardrail}}
  G2 --> TE[SDXL text encoders]
  TE --> UNET[U-Net denoising<br/>TensorRT engine on Triton<br/>or PyTorch + style LoRA]
  UNET --> VAE[VAE decode 1024 px]
  VAE --> PIX[Pixel post-processor<br/>background, grid, palette]
  PIX --> OUT[PNG / sprite sheet + library]
```

- **Image model:** Stable Diffusion XL 1.0 (FP16) with the fp16-fix VAE, in diffusers. The U-Net (95 % of the work)
  runs either in PyTorch or as a TensorRT engine served by Triton. Normalisation layers stay FP32 inside the FP16
  engine; an INT8 engine (ModelOpt calibration) is also supported (`backend/trt/`).
- **Pixel post-processor:** `backend/app/pixel.py`, plain NumPy/SciPy.
- **LLM features:** `backend/app/llm.py`, `rag.py`, `backend/guardrails/`.
- **Serving + monitoring:** `serving/docker-compose.yml` (Triton, TensorRT-LLM, DCGM exporter), Prometheus +
  Grafana dashboard in `monitoring/`, metrics at `/metrics`.

Technical notes and measurements: [docs/PLATFORM.md](docs/PLATFORM.md), [BENCHMARKS.md](BENCHMARKS.md).

### Performance (RTX 5080 16 GB, 1024², 30 steps, batch of 4)

| Backend | Images / minute | vs PyTorch |
|---|---|---|
| PyTorch FP16 | 12.7 | 1.00× |
| TensorRT FP16 on Triton | 19.6 | 1.54× |
| TensorRT INT8 on Triton | 22.9 | 1.80× |

LLM (Qwen3-4B NVFP4): ~100 tokens/s per request, 386 tokens/s with 4 at once; a prompt plus item card takes 2–3 s.

## API

The web UI uses a small JSON API on the same port (interactive docs at `http://127.0.0.1:8000/docs`):

| Endpoint | Purpose |
|---|---|
| `GET /api/config` | asset types, sizes, palettes, LoRAs, backends, settings |
| `POST /api/generate` | `{prompt, asset_type, size?, seed?, steps?, cfg?, batch?, lora?, lora_scale?, palette?, colors?, outline?}` |
| `POST /api/enhance` | `{subject, asset_type}` → prompt from the game bible + item card + guardrail results |
| `POST /api/assets/{id}/reprocess` | new pixel settings on an existing image |
| `GET /api/assets/{id}/png?scale=3` | finished PNG, optionally enlarged |
| `POST /api/assets/{id}/save`, `GET /api/library` | library |
| `POST /api/export` | `{ids, name, columns}` → sprite sheet PNG + JSON |
| `POST /api/bible/reindex` | re-read the game bible |

## Project layout

```
backend/app/        FastAPI app: generator, templates, pixel post-processor, LLM/RAG, settings, library
backend/guardrails/ NeMo Guardrails config (rails, prompts, actions)
backend/lora/       dataset builder, DALI preprocessing, LoRA trainer, A/B grids
backend/trt/        ONNX export, INT8 quantisation, TensorRT engine build, verification
backend/llm/        TensorRT-LLM engine build + Triton LLM repository
backend/bench/      benchmarks (latency, perf_analyzer, Nsight Systems, LLM)
frontend/           React + Vite web UI
serving/            docker-compose + Triton model repository
monitoring/         Prometheus + Grafana provisioning and dashboard
data/               game bible, palettes, LLM calibration texts, LoRA training data
scripts/            model downloader
setup.ps1 start.ps1 stop.ps1   (setup.sh start.sh stop.sh for Linux)
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `driver supports CUDA 12.x` during setup | update the NVIDIA driver to 580 or newer |
| Generation is very slow (30 s+ for 4 images) | the GPU ran out of memory and Windows is using shared memory: close other GPU apps (games, other AI tools), or set `VRAM_PROFILE=medium` / `low` |
| "LLM server down" in the UI | start the LLM (`setup.ps1 -Full -WithLLM`, or your own server and `LLM_BASE_URL`), or set `LLM_ENABLED=false` |
| Sprites come out as sheets of several characters | keep "remove background" on (only the main figure is kept); lower the CFG to 5–6; add details to the prompt |
| "⚠ check background" on a result | little background was removed: usually a frame or a scene; try another seed |
| Triton not ready | `docker logs asset-studio-triton`; rebuild the engine after updating the driver or container: delete `serving/model_repository/unet_fp16/1/model.plan` and run `.\setup.ps1 -Full` |
| Port 8000 in use | `STUDIO_PORT=8010` in `.env` |

## Licences

The studio's code is MIT-licensed ([LICENSE](LICENSE)). The models it downloads and the NVIDIA containers it uses
have their own licences, listed in [MODELS.md](MODELS.md). Most importantly, **SDXL and the pixel-art-xl LoRA use
CreativeML Open RAIL licences**: commercial use is allowed, but the licences' use restrictions apply to everything
you generate. You are responsible for how you use the images.

## Contributing

Issues and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). The pixel post-processor tests need no
GPU and no network:

```powershell
.venv\Scripts\python backend\tests\test_pixel.py
```

## Acknowledgements

Stability AI (SDXL), madebyollin (SDXL VAE fp16-fix), nerijs (pixel-art-xl), Qwen team (Qwen3), BAAI (BGE),
NVIDIA (TensorRT, Triton, TensorRT-LLM, ModelOpt, NeMo Guardrails, DALI, DCGM), Hugging Face (diffusers, PEFT),
Chroma, Prometheus and Grafana.
