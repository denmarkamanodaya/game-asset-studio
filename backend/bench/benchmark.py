"""Benchmark SDXL backends on the same prompts and seeds.
Run with the .venv python (Triton must be up for the triton-* backends):
    python backend/bench/benchmark.py --backends pytorch triton-fp16 triton-int8 --batches 1 4 --runs 3
Writes outputs/bench/<timestamp>.json, a quality grid PNG, and prints a Markdown table."""
import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pynvml as N  # noqa: E402
from PIL import Image  # noqa: E402

from backend.app import generator  # noqa: E402
from backend.app.templates import build_prompt  # noqa: E402

PROMPTS = [("sprite", "fire mage, red robe, staff"), ("icon", "flaming sword"), ("sprite", "knight in silver armor")]


class VramPeak:
    """Whole-GPU memory (all processes, incl. Triton in WSL) sampled every 20 ms."""
    def __enter__(self):
        N.nvmlInit(); self.h = N.nvmlDeviceGetHandleByIndex(0); self.peak = 0; self.util = []; self.stop = False
        self.t = threading.Thread(target=self._run, daemon=True); self.t.start(); return self

    def _run(self):
        while not self.stop:
            self.peak = max(self.peak, N.nvmlDeviceGetMemoryInfo(self.h).used)
            self.util.append(N.nvmlDeviceGetUtilizationRates(self.h).gpu); time.sleep(0.02)

    def __exit__(self, *a):
        self.stop = True; self.t.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["pytorch", "triton-fp16", "triton-int8"])
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--runs", type=int, default=3); ap.add_argument("--steps", type=int, default=30)
    a = ap.parse_args()
    out = ROOT / "outputs" / "bench"; out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rows, grid = [], {}
    for be in a.backends:
        for b in a.batches:
            pos, neg = build_prompt("sprite", "fire mage, red robe, staff")
            generator.generate(pos, neg, seed=1, steps=4, cfg=7, sampler="dpmpp_2m_karras", batch=b,
                               width=1024, height=1024, backend=be)                       # warm-up
            lat = []
            with VramPeak() as vp:
                for r in range(a.runs):
                    t, p = PROMPTS[r % len(PROMPTS)]
                    pos, neg = build_prompt(t, p)
                    imgs, info = generator.generate(pos, neg, seed=100 + r, steps=a.steps, cfg=7.0,
                                                    sampler="dpmpp_2m_karras", batch=b, width=1024, height=1024,
                                                    backend=be)
                    lat.append(info["gen_ms"] / 1000)
                    if b == a.batches[0]:
                        grid.setdefault(be, []).append(imgs[0])
            mean = sum(lat) / len(lat)
            rows.append({"backend": be, "batch": b, "steps": a.steps, "latency_s": round(mean, 2),
                         "per_image_s": round(mean / b, 2), "images_per_min": round(60 * b / mean, 1),
                         "peak_gpu_mem_gib": round(vp.peak / 2**30, 2),
                         "mean_gpu_util": round(sum(vp.util) / max(1, len(vp.util)), 1), "runs": lat})
            print(rows[-1], flush=True)
    json.dump(rows, open(out / f"{stamp}.json", "w"), indent=1)
    W = 320
    g = Image.new("RGB", (W * len(PROMPTS[: a.runs]), W * len(grid)), (30, 30, 36))
    for i, (be, ims) in enumerate(grid.items()):
        for j, im in enumerate(ims):
            g.paste(im.resize((W, W)), (j * W, i * W))
    g.save(out / f"{stamp}_quality.png")
    print("\n| Backend | Batch | Latency (s) | s / image | Images / min | Peak GPU memory (GiB) | GPU util % |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['backend']} | {r['batch']} | {r['latency_s']} | {r['per_image_s']} | {r['images_per_min']} | "
              f"{r['peak_gpu_mem_gib']} | {r['mean_gpu_util']} |")
    print(f"\nquality grid rows = {list(grid)}: outputs/bench/{stamp}_quality.png")


if __name__ == "__main__":
    main()
