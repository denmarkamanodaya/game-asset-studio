import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import torch
from backend.app import generator
from backend.app.templates import build_prompt
mode = sys.argv[1]
pipe = generator.get_pipe()
if mode == "keep_gpu":   # skip the move-to-CPU step
    orig = torch.nn.Module.to
    def to(self, *a, **k):
        if a and a[0] == "cpu": return self
        return orig(self, *a, **k)
    torch.nn.Module.to = to
pos, neg = build_prompt("sprite", "fire mage, red robe, staff")
generator._use_backend(pipe, "triton-fp16")
print("pipe.unet:", type(pipe.unet).__name__, "torch unet dev:", next(generator._torch_unet.parameters()).device)
sched = pipe.scheduler
print("scheduler:", type(sched).__name__, sched.config.get("use_karras_sigmas"), sched.config.get("timestep_spacing"))
imgs, info = generator.generate(pos, neg, seed=44, steps=30, cfg=7, sampler="dpmpp_2m_karras", batch=1, width=1024, height=1024, backend="triton-fp16")
imgs[0].resize((256, 256)).save(ROOT / f"outputs/_dbg2_{mode}.png"); print(info["gen_ms"])
