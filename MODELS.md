# Models and tools

## Models
| Model | Version | Licence | Source | VRAM | Notes |
|---|---|---|---|---|---|
| SDXL base 1.0 | diffusers, fp16 variant (U-Net 5.1 GB, text encoders 1.6 GB) | CreativeML Open RAIL++-M (commercial use allowed; use-based restrictions in the licence) | huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 | 8.97 GiB peak, batch 4 at 1024² | refiner skipped |
| SDXL VAE fp16-fix | 1.0 | MIT | huggingface.co/madebyollin/sdxl-vae-fp16-fix | ~0.3 GB | replaces the stock VAE, which overflows (NaN/black) in fp16 |

Downloaded 2026-12-12 without an HF token (both repos are public, no gating).

## NVIDIA / third-party tools
| Tool | Version | Licence |
|---|---|---|
| TensorRT (pip) | 11.5.0.63 | NVIDIA TensorRT SLA |
| Nsight Systems (redist zip) | 2026.5.2.448 | NVIDIA Software License Agreement (EULA in the archive) |
| Triton Inference Server (NGC container) | 26.11-py3 | BSD-3-Clause (server); NGC container terms for the image |
| Prometheus | 3.17.0 | Apache-2.0 |
| Grafana OSS | 13.4.0 | AGPL-3.0 |
| Docker Desktop | 4.102.0 | Docker Subscription Service Agreement (free for personal use / small business), accepted by the user on first launch |
