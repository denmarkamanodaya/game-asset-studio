"""A/B grid: base SDXL vs pixel-art-xl vs our LoRA on the same prompts and seeds (prompts not in the training set).
Writes outputs/lora/ab/<stamp>_grid.png (+ _pixel.png, .json). Usage (from backend/lora): python ab_grid.py [lora[@weight] ...] [--no-base] [--grid 64]"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from backend.app import generator, pixel  # noqa: E402
from backend.app.templates import ASSET_TYPES, build_prompt  # noqa: E402

def _variant(a):            # "name" or "name@0.7"
    n, _, w = a.partition("@")
    return (a, n, float(w or 1.0))


GRID = 32
if "--grid" in sys.argv:
    i = sys.argv.index("--grid"); GRID = int(sys.argv[i + 1]); del sys.argv[i:i + 2]
ARGS = [a for a in sys.argv[1:] if a != "--no-base"]
VARIANTS = ([] if "--no-base" in sys.argv else [("base SDXL", None, 1.0), ("pixel-art-xl", "pixel-art-xl", 1.0)]) + \
           [_variant(a) for a in (ARGS or ["ffpx"])]
CASES = [("sprite", "fire mage", "ffpx style, "), ("sprite", "frost wolf", "ffpx style, "),
         ("sprite", "elf ranger with a longbow", "ffpx style, "), ("icon", "iron gauntlet", "ffpx style, ")]
SEEDS = [7, 21]
OUT = ROOT / "outputs" / "lora" / "ab"; OUT.mkdir(parents=True, exist_ok=True)


def grid_error(img: Image.Image, g=None) -> float:
    """Mean abs difference between the image and its g x g box-downscale scaled back up (0 = perfect pixel grid)."""
    g = g or GRID
    a = np.asarray(img.convert("RGB").resize((256, 256), Image.BOX), dtype=np.float32)
    b = np.asarray(img.convert("RGB").resize((g, g), Image.BOX).resize((256, 256), Image.NEAREST), dtype=np.float32)
    return float(np.abs(a - b).mean())


T = 192
cells, stats = {}, []
for vname, lora, scale in VARIANTS:
    for kind, subj, trig in CASES:
        for seed in SEEDS:
            prompt = (trig + subj) if lora and lora not in ("pixel-art-xl",) else subj
            pos, neg = build_prompt(kind, prompt)
            t = ASSET_TYPES[kind]
            imgs, info = generator.generate(pos, neg, seed=seed, steps=30, cfg=7.0, sampler="dpmpp_2m_karras", batch=1,
                                            width=t["width"], height=t["height"], backend="pytorch", lora=lora, lora_scale=scale)
            px = pixel.process(imgs[0], pixel.PixelOptions(grid_w=GRID, grid_h=GRID, colors=24 if GRID >= 64 else 16, remove_bg=True, crop=True))
            ge = grid_error(imgs[0])
            cells[(vname, subj, seed)] = (imgs[0], px)
            stats.append({"variant": vname, "subject": subj, "seed": seed, "grid_error": round(ge, 2),
                          "bg_fraction": round(pixel.last_stats.get("bg_fraction", 0), 3), "gen_ms": info["gen_ms"]})
            print(stats[-1], flush=True)

cols = [(s, sd) for _, s, _ in CASES for sd in SEEDS]
stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
for which in ("grid", "pixel"):
    W = Image.new("RGB", (150 + len(cols) * (T + 4), 30 + len(VARIANTS) * (T + 4)), (32, 32, 40))
    d = ImageDraw.Draw(W)
    for c, (s, sd) in enumerate(cols):
        d.text((150 + c * (T + 4), 8), f"{s[:22]} #{sd}", fill=(220, 220, 220))
    for r, (vname, _, _) in enumerate(VARIANTS):
        d.text((6, 30 + r * (T + 4) + T // 2), vname, fill=(255, 210, 80))
        for c, (s, sd) in enumerate(cols):
            raw, px = cells[(vname, s, sd)]
            if which == "grid":
                tile = raw.convert("RGB").resize((T, T), Image.LANCZOS)
            else:
                tile = Image.new("RGB", (T, T), (200, 200, 205))
                p = px.resize((T, T), Image.NEAREST); tile.paste(p, mask=p.split()[3])
            W.paste(tile, (150 + c * (T + 4), 30 + r * (T + 4)))
    W.save(OUT / f"{stamp}_{which}.png")
summary = {v: round(float(np.mean([s["grid_error"] for s in stats if s["variant"] == v])), 2) for v, _, _ in VARIANTS}
(OUT / f"{stamp}.json").write_text(json.dumps({"summary_grid_error": summary, "cells": stats}, indent=1))
print("grid error (lower = cleaner pixel grid):", summary)
print(OUT / f"{stamp}_grid.png")
