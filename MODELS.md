# Models and tools

## Models
| Model | Version | Licence | Source | VRAM | Notes |
|---|---|---|---|---|---|
| SDXL base 1.0 | diffusers, fp16 variant (U-Net 5.1 GB, text encoders 1.6 GB) | CreativeML Open RAIL++-M (commercial use allowed; use-based restrictions in the licence) | huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 | 8.97 GiB peak, batch 4 at 1024² | refiner skipped |
| SDXL VAE fp16-fix | 1.0 | MIT | huggingface.co/madebyollin/sdxl-vae-fp16-fix | ~0.3 GB | replaces the stock VAE, which overflows (NaN/black) in fp16 |

| SDXL U-Net TensorRT FP16 engine | built 2026-12-12, TRT 11.5, batch 1–8, latent 112–144 | derived from SDXL (Open RAIL++-M) | `serving/model_repository/unet_fp16` | 5.2 GB plan, ~6.5 GB loaded | FP32 GroupNorm/LayerNorm islands |
| SDXL U-Net TensorRT INT8 engine | built 2026-12-12, ModelOpt 0.49 max calibration, 24 prompts × 20 steps | derived from SDXL (Open RAIL++-M) | `serving/model_repository/unet_int8` | 2.55 GB plan | cross-attention K/V kept FP16 |
| Qwen3-4B-Instruct-2507 | HF snapshot 2026-12-12 | Apache-2.0 | huggingface.co/Qwen/Qwen3-4B-Instruct-2507 | ~8 GB BF16 on disk | Phase 3 LLM |
| Qwen3-4B NVFP4 TensorRT-LLM engine | built 2026-12-12, TRT-LLM 1.2.1, FP8 KV | Apache-2.0 (derived) | `models/llm/qwen3-4b-nvfp4-engine` | 2.98 GB | NVFP4 instead of INT4: no INT4 GEMM on SM120 in TRT-LLM 1.2.1 |
| ffpx LoRA (ours) | trained 2026-12-12, rank 16, 600 steps | own work; training images are outputs of SDXL (Open RAIL++-M) + pixel-art-xl (CreativeML Open RAIL-M): keep those licences' use restrictions | `models/lora/ffpx/ffpx.safetensors` (+ step 200/400 checkpoints) | 45 MB | style LoRA, trigger `ffpx style`, use at weight 0.6 |
| ffpx64 LoRA (ours, ships in `styles/`) | trained 2026-12-12, rank 16, 600 steps × batch 4, 64×64 pixel grid | same terms as ffpx: derived from SDXL (CreativeML Open RAIL++-M) and pixel-art-xl outputs (CreativeML Open RAIL-M); the use-based restrictions of those licences apply to it and to images made with it | `styles/ffpx64/ffpx64.safetensors` | 45 MB | default style, trigger `ffpx style`, weight 0.6; dataset recipe: `backend/lora/make_dataset.py ffpx64 --grid 64` |
| BGE-small-en-v1.5 (embeddings) | HF snapshot 2026-12-12 | MIT | huggingface.co/BAAI/bge-small-en-v1.5 | 128 MB | RAG over the game bible, CPU |
| pixel-art-xl LoRA | 1.0 | CreativeML Open RAIL-M (base: SDXL base 1.0) | huggingface.co/nerijs/pixel-art-xl | 0.17 GB | Phase 4 style stand-in (user's choice); also selectable in the UI |

All downloads are public (no Hugging Face token, none gated): `scripts/download_models.py` fetches exactly these files.
Engines (TensorRT, TensorRT-LLM) are not distributed: `setup.ps1 -Full` builds them for the user's GPU.

## NVIDIA / third-party tools
| Tool | Version | Licence |
|---|---|---|
| TensorRT (pip) | 11.5.0.63 | NVIDIA TensorRT SLA |
| Nsight Systems (redist zip) | 2026.5.2.448 | NVIDIA Software License Agreement (EULA in the archive) |
| Triton Inference Server (NGC container) | 26.11-py3 (Triton 2.75.0, TensorRT 11.5) | BSD-3-Clause (server); NVIDIA Software License + AI product terms for the image |
| Triton + TensorRT-LLM (NGC container) | 26.07-trtllm-python-py3 | as above; TensorRT-LLM is Apache-2.0 |
| DCGM exporter (NGC container) | 4.5.2-4.8.1-ubuntu22.04 | Apache-2.0 |
| tritonclient (pip) | 2.75.0 | BSD-3-Clause |
| perf-analyzer (pip, used inside a container) | 2.61.0 | BSD-3-Clause |
| NVIDIA ModelOpt (pip) | 0.49.0 | Apache-2.0 |
| TensorRT-LLM (in the 26.07 container) | 1.2.1 | Apache-2.0 |
| NeMo Guardrails (pip) | 0.25.0 | Apache-2.0 |
| NVIDIA DALI (in the Triton 26.11 container) | 2.4.0 | Apache-2.0 |
| PEFT (pip) | 0.22.0 | Apache-2.0 |
| matplotlib (pip) | latest at install | PSF-based (matplotlib licence) |
| Chroma (pip) | 1.5.9 | Apache-2.0 |
| sentence-transformers (pip) | latest at install | Apache-2.0 |
| Prometheus | 3.17.0 | Apache-2.0 |
| Grafana OSS | 13.4.0 | AGPL-3.0 |
| Docker Desktop | 4.102.0 | Docker Subscription Service Agreement (free for personal use / small business), accepted by the user on first launch |
