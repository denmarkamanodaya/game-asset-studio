# Benchmarks

## Phase 0 – environment smoke test (2026-12-12)
- FP16 4096² matmul: ~17 TFLOPS. Not representative: LM Studio was using ~11.6 GB of VRAM and 95 % of the GPU at the time.

## Phase 1 – PyTorch baseline (2026-12-12)
SDXL base 1.0, diffusers 0.43, PyTorch 2.15 cu134, FP16, SDPA attention, VAE slicing, nothing else on the GPU.

| Asset type | Resolution | Steps | Sampler | Batch | Time (batch) | Per image | Peak VRAM |
|---|---|---|---|---|---|---|---|
| sprite | 1024×1024 | 30 | DPM++ 2M Karras | 4 | 19.0 s | 4.8 s | 8.97 GiB |
| icon | 1024×1024 | 30 | DPM++ 2M Karras | 2 | 9.5 s | 4.8 s | 8.95 GiB |
| tile (circular padding) | 1024×1024 | 30 | DPM++ 2M Karras | 2 | 9.7 s | 4.8 s | 9.46 GiB |
| backdrop | 1152×1008 | 30 | DPM++ 2M Karras | 2 | 10.7 s | 5.4 s | 9.21 GiB |

- Pipeline load from disk: 3.4 s (warm OS file cache).
- Pixel post-processing: 40–100 ms per image (CPU, NumPy).
- Batching barely helps per-image time (4.8 s at batch 2 and 4): at 1024² the U-Net is already compute-bound.
  Phase 2 measures whether TensorRT changes that.

## Phase 2 – TensorRT + Triton (2026-12-12)
Setup: SDXL base 1.0, 1024², 30 steps, DPM++ 2M Karras, CFG 7. Text encoders + VAE stay in PyTorch on Windows;
only the U-Net changes. TensorRT 11.5 engines built inside `tritonserver:26.11-py3` (Triton 2.75), served over gRPC
from WSL2. Peak GPU memory = whole GPU via NVML (all processes incl. Triton and ~1.5 GB for Windows).
Script: `backend/bench/benchmark.py`; raw results `outputs/bench/20261212-171734.json`.

| Backend | Batch | Latency (s) | s / image | Images / min | Speed-up | Peak GPU memory (GiB) | GPU util % |
|---|---|---|---|---|---|---|---|
| PyTorch FP16 (SDPA) | 1 | 4.82 | 4.82 | 12.4 | 1.00× | 13.5 | 97 |
| PyTorch FP16 (SDPA) | 4 | 18.94 | 4.73 | 12.7 | 1.00× | 13.9 | 99 |
| TensorRT FP16 on Triton | 1 | 3.12 | 3.12 | 19.2 | 1.55× | 14.2 | 85 |
| TensorRT FP16 on Triton | 4 | 12.24 | 3.06 | 19.6 | 1.54× | 14.8 | 91 |
| TensorRT INT8 on Triton | 1 | 2.92 | 2.92 | 20.6 | 1.66× | 13.0 | 82 |
| TensorRT INT8 on Triton | 4 | 10.47 | 2.62 | 22.9 | 1.80× | 13.2 | 91 |

Engines: FP16 5.2 GB (built in 121 s), INT8 2.55 GB (184 s). Only one U-Net engine is kept loaded (both + PyTorch
parts exceed 16 GB and Windows spills to shared memory: a batch of 4 then took 35 s instead of 10.5 s).

### Accuracy (one U-Net call vs PyTorch FP16, same inputs; `backend/trt/verify_engine.py`)
| Engine | t=999 rel. error | t=500 | t=50 | Image result |
|---|---|---|---|---|
| FP16, all-FP16 ONNX (first build) | 1.3 % | 4.7 % | 2.1 % | broken: CFG ×7 amplified the error into "crowds" |
| FP16, FP32 GroupNorm/LayerNorm (shipped) | 0.17 % | 0.18 % | 0.34 % | same as PyTorch |
| FP16, FP32 norms + FP32 attention | 0.17 % | 0.18 % | 0.34 % | same, but 4× slower (no fused attention) |
| INT8, all Conv/Linear (first build) | – | – | – | off-prompt grey etchings: text K/V inputs have amax 854 |
| INT8, cross-attn K/V kept FP16 (shipped) | 1.5 % | 3.4 % | 9.9 % | on-prompt, small detail changes (see image) |

![quality](docs/img/phase2-quality-pytorch-fp16-int8-v1.png)
Rows: PyTorch, TensorRT FP16, TensorRT INT8 (same seeds).

### Dynamic batching (perf_analyzer 2.61, gRPC, FP16 engine, concurrency 1–4)
Each request = one denoising step. "rows/s" = U-Net rows (images × 2 for CFG) per second.

| Request shape | Batching | c=1 | c=2 | c=3 | c=4 | p50 latency at c=4 |
|---|---|---|---|---|---|---|
| 1024² image (latent 128²), 2 rows | on | 22.9 | 23.8 | 23.8 | 23.9 | 334 ms |
| 1024² image (latent 128²), 2 rows | off | 23.5 | 23.9 | 23.9 | 23.8 | 334 ms |
| 896² image (latent 112²), 1 row | on | 22.2 | 22.7 | 25.4 | **27.4** | **146 ms** |
| 896² image (latent 112²), 1 row | off | 22.0 | 22.6 | 22.6 | 22.6 | 176 ms |

- At full size one request already saturates the GPU (compute-bound): batching adds nothing.
- With small requests batching gives +21 % throughput and −17 % latency at 4 clients.
- Gotchas found: Triton's config auto-complete silently re-adds `dynamic_batching` to TensorRT models (fixed with
  `--disable-auto-complete-config`); reloading a TensorRT model with a config override segfaulted Triton 2.75, so the
  no-batching runs restart the container instead.

### Nsight Systems (one 1024² image, 30 steps; `backend/bench/nsys_capture.ps1`, reports in `outputs/nsys/`)
| | PyTorch backend | Triton backend (client side) |
|---|---|---|
| GPU kernel time in this process | 4.66 s | 0.18 s (text encoders + VAE) |
| Kernel launches | 66,456 | 2,016 |
| Top kernels | CUTLASS sm80 GEMMs 30 %, flash-attention 10 %, cuDNN implicit-GEMM convs ~17 % | VAE convs |
| Top CUDA API time | cudaLaunchKernel 1.9 s, cudaMemcpyAsync 1.7 s | cudaMemcpyAsync 2.5 s (84 %) |

Bottleneck: in PyTorch, GEMM/conv compute plus 66k small kernel launches (many generic sm80 kernels on sm_120);
TensorRT fuses layers and picks sm_120 tactics. With Triton the client's cost is moving latents and embeddings
GPU→CPU→gRPC→container every step: ~1.0 s of the 11.0 s U-Net time (engine compute ≈ 10.0 s). CUDA shared memory
would remove it, but it can't cross the Windows/WSL2 boundary.

![grafana](docs/img/phase2-grafana-v1.jpg)

## Phase 3 – LLM on Triton (TensorRT-LLM), RAG, guardrails (2026-12-12)
Model: Qwen3-4B-Instruct-2507 → **NVFP4** TensorRT-LLM 1.2.1 engine (FP8 KV cache), Triton 2.71 `inflight_batcher_llm`
ensemble + OpenAI-compatible frontend (`backend/llm/`). Calibration: 178 in-domain samples (game-bible chunks and
prompt-enhancer requests in the Qwen chat format), `data/llm_calib/`.

| Step | Time |
|---|---|
| NVFP4 quantisation (ModelOpt, 178 samples) | 1 min 30 s |
| `trtllm-build` (max batch 4, 4k context, paged KV, FP8 context FMHA) | 65 s |
| Engine size | 2.98 GB (BF16 HF weights: 8 GB) |
| Server start (load engine + tokenizer models) | ~25 s |

LLM serving (`backend/bench/llm_bench.py`, 256-token answers, streaming):

| Concurrent requests | TTFT p50 | Decode tok/s per stream | Total tok/s |
|---|---|---|---|
| 1 | 34 ms | 104 | 102 |
| 2 | 22 ms | 103 | 197 |
| 4 | 27 ms | 102 | 386 |

In-flight batching: decode is memory-bandwidth-bound, so 4 streams cost almost the same per step as 1 → 3.8× throughput.

Application pipeline ("fire mage", sprite + item card):

| Stage | Time |
|---|---|
| Input rails (regex action + LLM self-check) | 30–300 ms (first call warms up) |
| RAG retrieval (BGE-small on CPU, Chroma) | ~20 ms |
| Prompt enhancement (≈470 prompt + 57 output tokens) | 0.6 s |
| Item card JSON (≈320 tokens max) | 1.3 s |
| Output rails (card rules + LLM self-check) | 35–180 ms |
| **Total LLM side** | **2.2–3.2 s** |
| SDXL batch of 4 (Triton FP16) | 12.9–14.2 s |

### VRAM budget with the LLM resident (16 GB card)
| Component | VRAM |
|---|---|
| Windows desktop + driver | 1.5 GB |
| LLM container (engine 2.8 GB, KV 8k tokens 0.56 GB, context/runtime) | 4.5 GB |
| SDXL U-Net TensorRT FP16 in Triton | 6.7 GB |
| PyTorch text encoders + VAE (diffusers) | 2.6 → 1.7 GB peak after the fixes below |

Fixes needed to fit: KV cache fixed at 8k tokens instead of "fraction of free memory"; TensorRT-LLM's 1 GB
pre-allocated KV-transfer buffer (for disaggregated serving) disabled with `TRTLLM_KVCACHE_TRANSFER_BUFFER_SIZE=0B`;
LoRA cache at 1 %; SDXL text encoders kept in RAM and moved to the GPU only to encode; VAE decode in 512 px tiles.

| SDXL Triton FP16 | LLM stopped | LLM resident, before fixes | LLM resident, after fixes |
|---|---|---|---|
| batch 4 | 12.7 s | 34.1 s (Windows spills VRAM to shared memory) | 14.2 s |
| batch 1 | 3.7 s | – | 4.5 s |
The last ~10 % is a small remaining spill; the INT8 U-Net (2.6 GB smaller) avoids it if speed matters more.

![phase 3 UI](docs/img/phase3-ui-fire-mage-v1.jpg)

## Phase 4 – LoRA: DALI preprocessing + SDXL LoRA training (2026-12-12)
Dataset `ffpx` (stand-in for your game's art): 44 images (28 characters/monsters, 16 items) made with SDXL +
pixel-art-xl → our pixel pipeline → 32×32, 16 colours, flattened on white (`backend/lora/make_dataset.py`, 6.4 s each).

![dataset](docs/img/phase4-dataset-ffpx-v1.png)

| Step | Setting | Result |
|---|---|---|
| DALI (in `tritonserver:26.11`, DALI 2.4.0) | GPU decode → nearest-neighbour resize to 1024 → pad/centre on white → + h-flip | 44 → 88 samples in 1.96 s |
| Cache | VAE (fp16-fix) latents + both text encoders, once | 11.5 s |
| LoRA | rank 16 / alpha 16 on `to_q,to_k,to_v,to_out.0` (all U-Net attention) | 23.2 M trainable (0.90 % of 2.59 B) |
| Precision | U-Net frozen in BF16, LoRA weights + AdamW state FP32, BF16 autocast, gradient checkpointing | |
| Optimiser | AdamW (fused), lr 1e-4, wd 1e-2, 50 warm-up steps, cosine decay, grad-clip 1.0 | |
| Run | 600 steps × batch 4 = 2,400 samples (27 epochs) | **11.3 min, 1.13 s/step, peak 7.84 GiB** |
| Loss (MSE, ε-prediction) | EMA 0.017 → 0.013 | |

(10-step smoke test at batch 2: 0.74 s/step, 6.5 GiB. Checkpointing trades ~30 % speed for memory; without it batch 4
at 1024² would not leave room on 16 GB.)

![training](docs/img/phase4-training-ffpx-v1.png)

### A/B: base vs pixel-art-xl vs ffpx (same prompts + seeds, prompts not in the training set; `backend/lora/ab_grid.py`)
"Grid error" = mean |raw − (32×32 box-downscale scaled back up)| on 0–255: how close the raw 1024² image already is
to a clean 32×32 pixel grid (lower = cleaner).

| Variant | Grid error | Notes |
|---|---|---|
| base SDXL | 17.4 | detailed "pixel-ish" art, sheets and scenery |
| pixel-art-xl (1.0) | 10.0 | clean pixel art, still sheet-prone |
| ffpx 600 steps @1.0 | 3.1 | exact 32-px grid, but overfit: washed colours, maroon/lavender cast, tinted backgrounds |
| ffpx step 200 @1.0 | 6.4 | noisy |
| ffpx step 400 @1.0 | 3.6 | overfit |
| **ffpx 600 steps @0.6 (UI default)** | **11.3** | crisp outlines, good contrast, follows prompts; best overall |
| ffpx step 200 @0.75 | 10.6 | close second |

![A/B](docs/img/phase4-ab-base-pixelartxl-ffpx-v1.png)
![A/B 32px](docs/img/phase4-ab-32px-v1.png)
![checkpoints and weights](docs/img/phase4-ab-checkpoints-weights-v1.png)

Why overfit: 44 synthetic images, 27 epochs, a narrow palette in the data. With real game art use more images, about
10–15 epochs (≈400 steps at batch 4) or rank 8, and keep the weight at 0.6–0.8.
Inference with a LoRA runs on the PyTorch U-Net: the TensorRT engines have fixed weights.

| LoRA inference (ffpx @0.6, LLM resident) | Time |
|---|---|
| batch 1 | 5.7 s |
| batch 2 | 10.7 s |
| batch 4 in one pass (8 U-Net rows with CFG → VRAM spill) | 35.0 s |
| **batch 4 in chunks of 2 (shipped)** | **21.3 s** |
| switching back to Triton FP16 (engine reload) | +~30 s once |
