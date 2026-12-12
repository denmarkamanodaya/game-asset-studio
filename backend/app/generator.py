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

_lock = threading.Lock()
_pipe: StableDiffusionXLPipeline | None = None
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
        _pipe.set_progress_bar_config(disable=True)
        _pipe.vae.enable_slicing()
        _base_sched_config = _pipe.scheduler.config
        load_seconds = time.perf_counter() - t
    return _pipe


def _set_seamless(pipe, on: bool):
    """Circular padding in every conv makes the image wrap around: seamless tiles."""
    mode = "circular" if on else "zeros"
    for m in list(pipe.unet.modules()) + list(pipe.vae.modules()):
        if isinstance(m, torch.nn.Conv2d):
            m.padding_mode = mode


def generate(prompt: str, negative: str, *, seed: int, steps: int, cfg: float, sampler: str,
             batch: int, width: int, height: int, seamless: bool = False):
    with _lock:
        pipe = get_pipe()
        cls, kw = SAMPLERS[sampler]
        pipe.scheduler = cls.from_config(_base_sched_config, **kw)
        _set_seamless(pipe, seamless)
        gens = [torch.Generator("cuda").manual_seed(seed + i) for i in range(batch)]
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); t = time.perf_counter()
        images = pipe(prompt=prompt, negative_prompt=negative, num_inference_steps=steps,
                      guidance_scale=cfg, width=width, height=height, num_images_per_prompt=batch,
                      generator=gens).images
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1000
        peak = torch.cuda.max_memory_allocated() / 2**30
        _set_seamless(pipe, False)
    return images, {"gen_ms": round(ms), "peak_vram_gib": round(peak, 2),
                    "seeds": [seed + i for i in range(batch)]}
