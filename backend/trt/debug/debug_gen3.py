import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import torch
from backend.app import generator, triton_unet
from backend.app.templates import build_prompt
pipe = generator.get_pipe(); real = pipe.unet
orig_to = torch.nn.Module.to
torch.nn.Module.to = lambda self, *a, **k: self if (a and a[0] == "cpu") else orig_to(self, *a, **k)
orig_fwd = triton_unet.TritonUNet.forward
n = [0]
def fwd(self, sample, timestep, encoder_hidden_states, timestep_cond=None, cross_attention_kwargs=None, added_cond_kwargs=None, return_dict=False, **_):
    b = orig_fwd(self, sample, timestep, encoder_hidden_states, added_cond_kwargs=added_cond_kwargs)[0]
    with torch.inference_mode():
        a = real(sample, timestep, encoder_hidden_states=encoder_hidden_states, added_cond_kwargs=added_cond_kwargs, return_dict=False)[0]
    if n[0] % 6 == 0:
        print(n[0], "t", timestep, sample.dtype, sample.is_contiguous(), encoder_hidden_states.dtype,
              {k: (v.dtype, tuple(v.shape)) for k, v in added_cond_kwargs.items()},
              "cos", round(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), 0).item(), 4), flush=True)
    n[0] += 1
    return (b,)
triton_unet.TritonUNet.forward = fwd
pos, neg = build_prompt("sprite", "fire mage, red robe, staff")
imgs, info = generator.generate(pos, neg, seed=44, steps=30, cfg=7, sampler="dpmpp_2m_karras", batch=1, width=1024, height=1024, backend="triton-fp16")
imgs[0].resize((256,256)).save(ROOT / "outputs/_dbg3.png"); print("saved", info["gen_ms"])
