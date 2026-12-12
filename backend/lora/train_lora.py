"""SDXL LoRA training (diffusers + PEFT), BF16 mixed precision, AdamW.

  data/lora/<name>/prep/*.npy + .txt  (from dali_preprocess.py)  ->  models/lora/<name>/<name>.safetensors
  logs: outputs/lora/<name>/train_log.csv, training.png, run.json

Usage (from backend/lora):  python train_lora.py [name] [--steps 800] [--rank 16] [--lr 1e-4] [--batch 2]
Needs ~12-14 GB of VRAM: stop the Triton/LLM containers first (stop.ps1, or `docker compose stop` in serving/).
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SDXL = ROOT / "models" / "sdxl-base-1.0"
VAE_FIX = ROOT / "models" / "sdxl-vae-fp16-fix"

ap = argparse.ArgumentParser()
ap.add_argument("name", nargs="?", default="ffpx")
ap.add_argument("--steps", type=int, default=800)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--warmup", type=int, default=50)
ap.add_argument("--save-every", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default=None, help="dataset name under data/lora (default: same as name)")
args = ap.parse_args()

DATA = ROOT / "data" / "lora" / (args.data or args.name) / "prep"
OUT_MODEL = ROOT / "models" / "lora" / args.name
LOGDIR = ROOT / "outputs" / "lora" / args.name
OUT_MODEL.mkdir(parents=True, exist_ok=True); LOGDIR.mkdir(parents=True, exist_ok=True)
torch.manual_seed(args.seed); random.seed(args.seed)
dev = "cuda"
GiB = 2**30


def vram():
    return torch.cuda.memory_allocated() / GiB, torch.cuda.max_memory_allocated() / GiB


# ------------------------------------------------------------------ 1. cache latents + text embeddings
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel  # noqa: E402
from diffusers.utils import convert_state_dict_to_diffusers  # noqa: E402
from peft import LoraConfig  # noqa: E402
from peft.utils import get_peft_model_state_dict  # noqa: E402

t0 = time.perf_counter()
samples = sorted(DATA.glob("*.npy"))
if not samples:
    sys.exit(f"no data in {DATA}: run dali_preprocess.py first")
caps = [p.with_suffix(".txt").read_text().strip() for p in samples]

pipe = StableDiffusionXLPipeline.from_pretrained(SDXL, vae=AutoencoderKL.from_pretrained(VAE_FIX, torch_dtype=torch.float16),
                                                 unet=None, torch_dtype=torch.float16, variant="fp16")
pipe.vae.to(dev); pipe.text_encoder.to(dev); pipe.text_encoder_2.to(dev)
latents, pe, ppe = [], [], []
with torch.no_grad():
    for p, cap in zip(samples, caps):
        img = torch.from_numpy(np.load(p)).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).to(dev, torch.float16)
        latents.append((pipe.vae.encode(img).latent_dist.sample() * pipe.vae.config.scaling_factor).cpu())
        e, _, pooled, _ = pipe.encode_prompt(cap, device=dev, num_images_per_prompt=1, do_classifier_free_guidance=False)
        pe.append(e.cpu()); ppe.append(pooled.cpu())
del pipe; torch.cuda.empty_cache()
cache_s = time.perf_counter() - t0
print(f"cached {len(samples)} latents + embeddings in {cache_s:.1f} s", flush=True)

# ------------------------------------------------------------------ 2. U-Net (frozen, BF16) + LoRA adapters (FP32)
unet = UNet2DConditionModel.from_pretrained(SDXL, subfolder="unet", torch_dtype=torch.bfloat16, variant="fp16").to(dev)
unet.requires_grad_(False)
unet.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
                            target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
params = [p for p in unet.parameters() if p.requires_grad]
for p in params:
    p.data = p.data.float()                      # trainable weights + optimizer state in FP32, compute in BF16
unet.enable_gradient_checkpointing()
unet.train()
n_train = sum(p.numel() for p in params); n_all = sum(p.numel() for p in unet.parameters())
print(f"LoRA rank {args.rank}: {n_train/1e6:.1f} M trainable of {n_all/1e9:.2f} B ({100*n_train/n_all:.2f} %)", flush=True)

opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8, fused=True)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) *
                                          0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
noise_sched = DDPMScheduler.from_pretrained(SDXL, subfolder="scheduler")
time_ids = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=dev, dtype=torch.bfloat16)

# ------------------------------------------------------------------ 3. train
log = open(LOGDIR / "train_log.csv", "w", newline="")
w = csv.writer(log); w.writerow(["step", "loss", "loss_ema", "lr", "vram_alloc_gib", "vram_peak_gib", "step_s"])
torch.cuda.reset_peak_memory_stats()
order, ema, t_train = [], None, time.perf_counter()
for step in range(1, args.steps + 1):
    ts = time.perf_counter()
    if len(order) < args.batch:
        order += random.sample(range(len(samples)), len(samples))
    idx, order = order[:args.batch], order[args.batch:]
    x0 = torch.cat([latents[i] for i in idx]).to(dev, torch.bfloat16)
    enc = torch.cat([pe[i] for i in idx]).to(dev, torch.bfloat16)
    pooled = torch.cat([ppe[i] for i in idx]).to(dev, torch.bfloat16)
    noise = torch.randn_like(x0)
    t = torch.randint(0, noise_sched.config.num_train_timesteps, (len(idx),), device=dev)
    xt = noise_sched.add_noise(x0, noise, t)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = unet(xt, t, enc, added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids.repeat(len(idx), 1)}).sample
    loss = F.mse_loss(pred.float(), noise.float())        # epsilon prediction
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
    a, pk = vram()
    w.writerow([step, f"{loss.item():.5f}", f"{ema:.5f}", f"{sched.get_last_lr()[0]:.2e}", f"{a:.2f}", f"{pk:.2f}",
                f"{time.perf_counter() - ts:.3f}"])
    if step % 25 == 0 or step == 1:
        log.flush()
        el = time.perf_counter() - t_train
        print(f"step {step}/{args.steps} loss {loss.item():.4f} ema {ema:.4f} peak {pk:.2f} GiB "
              f"{el/step:.2f} s/step eta {el/step*(args.steps-step)/60:.1f} min", flush=True)
    if step % args.save_every == 0 or step == args.steps:
        sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
        dst = OUT_MODEL if step == args.steps else OUT_MODEL / "checkpoints"
        dst.mkdir(exist_ok=True)
        StableDiffusionXLPipeline.save_lora_weights(dst, unet_lora_layers={k: v.to(torch.float16) for k, v in sd.items()},
                                                    weight_name=f"{args.name}.safetensors" if step == args.steps
                                                    else f"{args.name}_step{step}.safetensors")
log.close()
train_s = time.perf_counter() - t_train
run = {"name": args.name, "samples": len(samples), "steps": args.steps, "batch": args.batch, "rank": args.rank,
       "lr": args.lr, "optimizer": "AdamW (fused, wd 1e-2)", "precision": "BF16 autocast, FP32 LoRA weights",
       "gradient_checkpointing": True, "cache_s": round(cache_s, 1), "train_s": round(train_s, 1),
       "s_per_step": round(train_s / args.steps, 3), "peak_vram_gib": round(torch.cuda.max_memory_allocated() / GiB, 2),
       "final_loss_ema": round(ema, 4), "trainable_params_m": round(n_train / 1e6, 2)}
(LOGDIR / "run.json").write_text(json.dumps(run, indent=1))
print(json.dumps(run), flush=True)

# ------------------------------------------------------------------ 4. plot
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
rows = list(csv.DictReader(open(LOGDIR / "train_log.csv")))
s = [int(r["step"]) for r in rows]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(s, [float(r["loss"]) for r in rows], alpha=.3, label="loss"); ax[0].plot(s, [float(r["loss_ema"]) for r in rows], label="EMA")
ax[0].set_title("training loss (MSE, epsilon)"); ax[0].legend()
ax[1].plot(s, [float(r["vram_alloc_gib"]) for r in rows], label="allocated"); ax[1].plot(s, [float(r["vram_peak_gib"]) for r in rows], label="peak")
ax[1].set_title("VRAM (GiB)"); ax[1].legend()
ax[2].plot(s, [float(r["step_s"]) for r in rows]); ax[2].set_title("seconds per step")
for a in ax:
    a.set_xlabel("step")
fig.tight_layout(); fig.savefig(LOGDIR / "training.png", dpi=110)
