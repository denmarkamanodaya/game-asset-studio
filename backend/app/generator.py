"""SDXL base 1.0 via diffusers (PyTorch, FP16). Phase 2 swaps the U-Net for a TensorRT engine on Triton."""
import threading
import time

import torch
from diffusers import (AutoencoderKL, DDIMScheduler, DPMSolverMultistepScheduler,
                       EulerAncestralDiscreteScheduler, EulerDiscreteScheduler,
                       StableDiffusionXLPipeline, UniPCMultistepScheduler)

from .config import SDXL_DIR, VAE_FIX_DIR

SAMPLERS = {
    "dpmpp_2m_karras": (DPMSolverMultistepScheduler, {"use_karras_sigmas": True}),
    "dpmpp_2m_sde_karras": (DPMSolverMultistepScheduler, {"use_karras_sigmas": True,
                                                          "algorithm_type": "sde-dpmsolver++"}),
    "euler": (EulerDiscreteScheduler, {}),
    "euler_a": (EulerAncestralDiscreteScheduler, {}),
    "unipc": (UniPCMultistepScheduler, {}),
    "ddim": (DDIMScheduler, {}),
}

BACKENDS = {"pytorch": None, "triton-fp16": "unet_fp16", "triton-int8": "unet_int8"}

# The two text encoders (1.6 GB) run once per request. Keeping them in RAM and moving them to the GPU only to
# encode (~0.15 s over PCIe 5) leaves room for the LLM next to SDXL on a 16 GB card (see BENCHMARKS.md, Phase 3).
OFFLOAD_TEXT_ENCODERS = True

_lock = threading.Lock()
_pipe: StableDiffusionXLPipeline | None = None
_torch_unet = None
_triton_unets: dict = {}
_base_sched_config = None
load_seconds: float | None = None


def get_pipe() -> StableDiffusionXLPipeline:
    global _pipe, _base_sched_config, load_seconds
    if _pipe is None:
        t = time.perf_counter()
        vae = AutoencoderKL.from_pretrained(VAE_FIX_DIR, torch_dtype=torch.float16)
        _pipe = StableDiffusionXLPipeline.from_pretrained(
            SDXL_DIR, vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
        _pipe.to("cuda")
        if OFFLOAD_TEXT_ENCODERS:
            _pipe.text_encoder.to("cpu"); _pipe.text_encoder_2.to("cpu"); torch.cuda.empty_cache()
        _pipe.set_progress_bar_config(disable=True)
        _pipe.vae.enable_slicing()
        # Decode in 512 px tiles (default tile = 1024, i.e. never tiles at 1024²): VAE peak ~2.3 -> ~0.7 GB.
        _pipe.vae.enable_tiling()
        _pipe.vae.tile_sample_min_size = 512
        _pipe.vae.tile_latent_min_size = 64
        _base_sched_config = _pipe.scheduler.config
        load_seconds = time.perf_counter() - t
    return _pipe


def _use_backend(pipe, backend: str):
    """Swap the U-Net: the PyTorch module (moved to the GPU only when used) or a Triton client."""
    global _torch_unet
    from .triton_unet import TritonUNet
    if _torch_unet is None:
        _torch_unet = pipe.unet
    if backend == "pytorch":
        from .triton_unet import ensure_only, triton_ready
        if triton_ready():
            ensure_only(None)       # free the engine's VRAM for the 5 GB PyTorch U-Net
        if next(_torch_unet.parameters()).device.type != "cuda":
            _torch_unet.to("cuda")
        object.__setattr__(pipe, "unet", _torch_unet)
        return
    model = BACKENDS[backend]
    from .triton_unet import ensure_only
    ensure_only(model)
    if model not in _triton_unets:
        _triton_unets[model] = TritonUNet(_torch_unet.config, _torch_unet.add_embedding.linear_1.in_features, model)
    if next(_torch_unet.parameters()).device.type == "cuda":
        _torch_unet.to("cpu"); torch.cuda.empty_cache()      # free ~5 GB of VRAM for Triton
    object.__setattr__(pipe, "unet", _triton_unets[model])


def _set_seamless(pipe, on: bool):
    """Circular padding in every conv makes the image wrap around: seamless tiles.
    (TensorRT engines are built with zero padding, so tiles always use the PyTorch U-Net.)"""
    mode = "circular" if on else "zeros"
    mods = list(pipe.vae.modules()) + (list(_torch_unet.modules()) if _torch_unet is not None else [])
    for m in mods:
        if isinstance(m, torch.nn.Conv2d):
            m.padding_mode = mode


def _encode(pipe, prompt: str, negative: str, batch: int) -> dict:
    tes = (pipe.text_encoder, pipe.text_encoder_2)
    if OFFLOAD_TEXT_ENCODERS:
        for te in tes:
            te.to("cuda", non_blocking=True)
    with torch.no_grad():
        pe, npe, ppe, nppe = pipe.encode_prompt(prompt=prompt, device="cuda", num_images_per_prompt=batch,
                                                do_classifier_free_guidance=True, negative_prompt=negative)
    if OFFLOAD_TEXT_ENCODERS:
        for te in tes:
            te.to("cpu")
        torch.cuda.empty_cache()
    return {"prompt_embeds": pe, "negative_prompt_embeds": npe, "pooled_prompt_embeds": ppe,
            "negative_pooled_prompt_embeds": nppe}


def generate(prompt: str, negative: str, *, seed: int, steps: int, cfg: float, sampler: str,
             batch: int, width: int, height: int, seamless: bool = False, backend: str = "pytorch"):
    if seamless:
        backend = "pytorch"
    with _lock:
        pipe = get_pipe()
        _use_backend(pipe, backend)
        cls, kw = SAMPLERS[sampler]
        pipe.scheduler = cls.from_config(_base_sched_config, **kw)
        _set_seamless(pipe, seamless)
        gens = [torch.Generator("cuda").manual_seed(seed + i) for i in range(batch)]
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); t = time.perf_counter()
        emb = _encode(pipe, prompt, negative, batch)
        images = pipe(**emb, num_inference_steps=steps, guidance_scale=cfg, width=width, height=height,
                      generator=gens).images
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1000
        peak = torch.cuda.max_memory_allocated() / 2**30
        _set_seamless(pipe, False)
    info = {"gen_ms": round(ms), "peak_vram_gib": round(peak, 2), "seeds": [seed + i for i in range(batch)],
            "backend": backend}
    if backend != "pytorch":
        u = pipe.unet; info["triton_calls"] = u.calls; info["triton_rpc_ms"] = round(u.rpc_ms); u.calls = 0; u.rpc_ms = 0
    return images, info
