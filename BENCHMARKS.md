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
