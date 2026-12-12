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

## Phase 2 – Speed: ONNX, TensorRT, INT8, Triton, monitoring
Built: U-Net → ONNX (dynamic batch/H/W) → TensorRT FP16 and INT8 engines → Triton with dynamic batching; the app's
diffusers pipeline calls Triton per step. perf_analyzer, DCGM → Prometheus → Grafana, Nsight Systems.
- **ONNX → TensorRT:** the engine is built for one GPU and one TensorRT version (here 11.5, built inside the Triton
  container that serves it). Optimisation profiles (min/opt/max shapes) define the dynamic range; TensorRT times kernel
  "tactics" for the opt shape. The builder fuses layers (conv+bias+act, attention → one flash-attention kernel).
- **Precision is a design choice:** TensorRT 11 networks are *strongly typed*: each layer runs in the type the ONNX
  says. All-FP16 LayerNorm/GroupNorm statistics lost accuracy (2–5 %), and **CFG multiplies errors** in
  `cond − uncond` by the guidance scale. Fix: FP32 islands for norms only. Upcasting attention too blocked the fused
  attention kernel (4× slower); fused flash attention already accumulates in FP32.
- **INT8 post-training quantisation (PTQ):** calibration runs real data through the model to record each activation's
  range (amax, "max" calibrator); scale = amax/127. Explicit quantisation = Q/DQ nodes in the ONNX; TensorRT fuses
  DQ→Conv←DQ into INT8 kernels. Weights: per-channel scales; activations: per-tensor. **Outliers break per-tensor
  INT8**: the text embeddings (amax 854) feeding cross-attention K/V lost the prompt; keeping those layers FP16 (mixed
  precision) fixed it. INT8 halves engine size and gave +17 % over FP16 here, with small visual changes.
- **Triton:** model repository (`config.pbtxt` + versioned plan files), explicit model control (load/unload on demand),
  `max_batch_size` + `dynamic_batching` (preferred size, queue delay). Batching only helps when a single request does
  not saturate the GPU (compute- vs latency-bound). Metrics on :8002 (`nv_inference_*`, `nv_gpu_*`).
- **perf_analyzer:** measures throughput/latency vs concurrency; the curve flattens where the GPU saturates.
- **Monitoring:** NVML is the library under nvidia-smi and DCGM; DCGM exporter (works under WSL2 for device fields:
  util, power, clocks, FB memory, energy) → Prometheus → Grafana. Watch GPU util, VRAM, power, queue vs compute time.
- **Nsight Systems:** timeline of CUDA API calls and kernels. The PyTorch run shows launch overhead (66k launches)
  and which kernels dominate; the Triton client run shows the cost is now data movement (cudaMemcpy), not compute.

## Phase 3 – LLM serving, RAG, guardrails
Built: Qwen3-4B → NVFP4 TensorRT-LLM engine → Triton (in-flight batching, OpenAI API); game bible → BGE embeddings →
Chroma; prompt enhancer + item-card generator with temperature/top-p; NeMo Guardrails input/output rails.
- **TensorRT-LLM workflow:** HF checkpoint → `quantize.py`/`convert_checkpoint.py` (TRT-LLM checkpoint) →
  `trtllm-build` (engine with plugins: GEMM, GPT attention, paged context FMHA) → Triton `tensorrtllm` backend.
  The ensemble = preprocessing (tokenise) → tensorrt_llm → postprocessing (detokenise); BLS is the Python-scripted
  alternative. Know: max_batch_size, max_input_len / max_seq_len, max_num_tokens, paged KV cache.
- **Quantisation formats:** weight-only INT4/INT8 (weights compressed, compute in FP16), AWQ (activation-aware
  weight scaling), SmoothQuant (W8A8), FP8 (Hopper+), **NVFP4** (Blackwell: 4-bit float, 16-value blocks with FP8
  scales, weights *and* activations, native tensor-core support). Hardware decides: TRT-LLM 1.2.1 has no INT4
  weight-only GEMM for SM120 (RTX 50xx), so NVFP4 it is. Calibrate on in-domain data. FP8 KV cache halves KV memory.
- **In-flight (continuous) batching + paged KV cache:** new requests join the running batch every iteration; KV is
  stored in fixed blocks (32 tokens) like virtual memory. Decode is memory-bandwidth-bound, so throughput scales
  ~linearly with concurrency (102 → 386 tok/s at 4 streams) while per-stream speed stays flat.
  Metrics: TTFT (prefill), tokens/s per stream (decode), total throughput.
- **Sampling:** temperature rescales logits (0 = greedy, higher = flatter); top-p keeps the smallest token set whose
  probability sums to p; top-k keeps k tokens. Use low temperature for JSON / rule-following, higher for creativity.
- **RAG:** chunk by meaning (one bible entry per chunk), embed with a retrieval model (BGE + its query instruction),
  cosine similarity in a vector DB (Chroma, HNSW index), put top-k chunks in the system prompt. Grounding beats
  fine-tuning for facts that change: edit the bible → re-index → new answers, no training.
- **Structured output:** ask for JSON with exact keys, parse, validate against rules, feed the errors back for one
  repair round. (Guided decoding with XGrammar in TRT-LLM is the stronger option.)
- **NeMo Guardrails:** config.yml + Colang flows + prompts + Python actions. Input rails screen the request, output
  rails screen the answer. Layer cheap deterministic checks (regex, schema, ranges from the bible: ms) before LLM
  self-check rails (tens of ms here). `LLMRails.check()` runs rails without generating.
- **Prompt engineering for diffusion:** CLIP sees 77 tokens; everything after is silently dropped. Put composition
  first, fit by priority, and keep negative prompts short (our anti-sheet negatives were being cut off).

## Phase 4 – Customisation: LoRA, DALI, training
Built: dataset → DALI GPU preprocessing → SDXL LoRA (PEFT) with AdamW + BF16 → A/B grid → LoRA selector in the UI.
- **LoRA:** freeze W, learn ΔW = B·A with rank r ≪ d (here r = 16 → 23 M params, 0.9 % of the U-Net, 45 MB file).
  alpha/r scales the update; B starts at zero, so training starts from the base model. Inference: add the adapter
  (switchable, weight 0–1.5) or merge it into W. Other PEFT methods: prefix/prompt tuning, adapters, (IA)³, QLoRA
  (LoRA on a 4-bit base). Full fine-tuning updates all weights (far more memory: weights + grads + 2 Adam states).
- **Diffusion training objective:** add noise at a random timestep t to the clean latent, predict the noise (ε),
  MSE loss. Loss is noisy because it depends on t: watch the EMA and the *images*, not the raw loss.
  Text encoders and VAE stay frozen: cache latents and embeddings once (11 s instead of every step).
- **Mixed precision:** BF16 has FP32's exponent range (no loss scaling needed, unlike FP16) with 8-bit mantissa.
  Keep trainable weights and optimizer state in FP32, compute in BF16 (autocast). AdamW = Adam with decoupled weight
  decay; warm-up + cosine schedule; gradient clipping. Memory levers: gradient checkpointing (recompute activations,
  ~30 % slower), smaller batch + gradient accumulation, 8-bit optimizers.
- **DALI:** GPU data loading/augmentation (nvJPEG decode, resize, crop, flip, normalise) to keep the GPU fed and the
  CPU free; pipelines are graphs of operators run in batches; also a Triton backend for server-side preprocessing.
  Linux-only → here it runs in the Triton container. Nearest-neighbour interpolation keeps pixel art crisp.
- **Evaluation:** same prompts + seeds across variants (A/B grid), held-out prompts, a task metric (grid error) plus
  visual checks. Over-training shows as colour cast / loss of prompt adherence: pick an earlier checkpoint or a
  lower adapter weight. Overfitting risk grows with few images × many epochs.

## Precision lab (kept on purpose)
`models/onnx/` keeps three U-Net exports that differ only in precision, to reproduce the Phase 2 findings:
- `unet_fp16_c`: everything FP16 → engine is fast but drifts 2–5 % per step; CFG ×7 turns that into "crowd" images.
- `unet_mixed` (shipped): FP32 GroupNorm/LayerNorm islands → 0.2 % error, full speed.
- `unet_mixed_attn32`: FP32 attention too → same accuracy, 4× slower (no fused flash-attention kernel).
Try it: build into a spare Triton model, compare, generate:

    docker run --rm --gpus all -v C:\asset-studio:/work nvcr.io/nvidia/tritonserver:26.11-py3 `
        bash /work/backend/trt/build_engine.sh unet_fp16_c unet_fp16      # overwrites the served FP16 engine!
    .venv\Scripts\python backend\trt\verify_engine.py unet_fp16            # relative error vs PyTorch
Rebuild `unet_mixed` into `unet_fp16` afterwards to restore the shipped engine.
