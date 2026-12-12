import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import torch
from backend.app import generator, triton_unet
from backend.app.templates import build_prompt
pipe = generator.get_pipe(); real = pipe.unet
cap = {}
def grab(tag):
    def f(sample, timestep, encoder_hidden_states, added_cond_kwargs=None, **k):
        if tag not in cap:
            cap[tag] = dict(sample=sample.float().cpu(), ehs=encoder_hidden_states.float().cpu(), t=timestep,
                            **{kk: v.float().cpu() for kk, v in added_cond_kwargs.items()})
        return (torch.zeros_like(sample),)
    return f
pos, neg = build_prompt("sprite", "fire mage, red robe, staff")
real.forward = grab("pytorch")
generator.generate(pos, neg, seed=44, steps=2, cfg=7, sampler="dpmpp_2m_karras", batch=1, width=1024, height=1024, backend="pytorch")
triton_unet.TritonUNet.forward = lambda self, s, t, encoder_hidden_states=None, **k: grab("triton")(s, t, encoder_hidden_states, **k)
generator.generate(pos, neg, seed=44, steps=2, cfg=7, sampler="dpmpp_2m_karras", batch=1, width=1024, height=1024, backend="triton-fp16")
a, b = cap["pytorch"], cap["triton"]
for k in a:
    if torch.is_tensor(a[k]) and a[k].dim() > 0:
        print(k, tuple(a[k].shape), "max|diff|", (a[k] - b[k]).abs().max().item())
    else:
        print(k, a[k], b[k])
print("time_ids pytorch", a["time_ids"][0].tolist(), "triton", b["time_ids"][0].tolist())
