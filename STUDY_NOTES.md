# NCA-GENM study notes

## Phase 0 – Environment
- Blackwell consumer GPUs are compute capability 12.0 (sm_120); software must be built for CUDA ≥ 12.8 to target it.
- The driver's CUDA version (13.5) sets the maximum runtime; wheels built for CUDA 13.4 run on it.
- TensorRT builds a hardware-specific engine (plan) from a network definition. Engines aren't portable across GPU architectures or TensorRT versions.
- Triton is Linux/container-first. On Windows we rebuild its key ideas (model repository, dynamic batching, metrics endpoint) so they can be learned hands-on.
- NVML is the library behind nvidia-smi and DCGM; we export from it directly to Prometheus.

## Phase 1 – Generator core (SDXL in PyTorch)
Built: SDXL text-to-image with seed / CFG / steps / sampler controls, 4-image batches, a pixel post-processor and an asset library.
- **Latent diffusion:** SDXL denoises a 128×128×4 latent (1024² ÷ 8 by the VAE). Two text encoders (CLIP ViT-L + OpenCLIP bigG) condition the U-Net through cross-attention; the VAE decoder turns the final latent into pixels.
- **Classifier-free guidance (CFG):** each step runs the U-Net on the prompt and the negative prompt and mixes them: `uncond + cfg × (cond − uncond)`. That doubles U-Net work per step. Higher CFG follows the prompt more closely but oversaturates.
- **Steps and samplers (schedulers):** the scheduler decides the noise levels and the update rule. DPM++ 2M Karras gets good results in 25–30 steps; ancestral samplers (Euler a) add fresh noise each step, so they don't converge to one image.
- **Seeds:** the seed sets the starting latent noise. Same seed + same settings = same image, which is why the library stores every parameter. A batch uses seeds s, s+1, s+2…
- **FP16 numerics:** the stock SDXL VAE overflows in FP16; the fp16-fix VAE rescales internal activations. FP16 halves memory and uses Tensor Cores; BF16 has a wider range but less precision.
- **Prompt engineering matters for base models:** "game sprite" made SDXL draw sprite *sheets*; rewording to "a single …, solo" plus negatives ("sprite sheet, lineup") fixed most seeds. A LoRA (Phase 4) is the stronger fix.
- **Seamless tiles:** switching every Conv2d to circular padding makes the image wrap around at the edges.
