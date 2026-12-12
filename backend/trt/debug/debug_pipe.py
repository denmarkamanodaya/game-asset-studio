import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from backend.app import generator
from backend.app.triton_unet import TritonUNet
pipe = generator.get_pipe()
tu = TritonUNet(pipe.unet.config, pipe.unet.add_embedding.linear_1.in_features, "unet_fp16")
real = pipe.unet
n = [0]
def hook(sample, timestep, encoder_hidden_states, **kw):
    with torch.inference_mode():
        ac = kw["added_cond_kwargs"]; a = torch.cat([real(sample[i:i+2], timestep, encoder_hidden_states=encoder_hidden_states[i:i+2], added_cond_kwargs={k: v[i:i+2] for k, v in ac.items()}, return_dict=False)[0] for i in range(0, sample.shape[0], 2)])
    b = tu(sample, timestep, encoder_hidden_states, added_cond_kwargs=kw["added_cond_kwargs"])[0]
    if n[0] < 3 or n[0] % 10 == 0:
        print(n[0], "t", timestep.item() if torch.is_tensor(timestep) else timestep, "dtype", sample.dtype, tuple(sample.shape),
              "tid", kw["added_cond_kwargs"]["time_ids"][0].tolist(), "cos rows", [round(torch.nn.functional.cosine_similarity(a[r].float().flatten(), b[r].float().flatten(), 0).item(), 4) for r in range(a.shape[0])])
    n[0] += 1
    return (b,)
class W(torch.nn.Module):
    def __init__(s): super().__init__(); s.config = real.config; s.add_embedding = real.add_embedding
    dtype = torch.float16
    device = torch.device("cuda")
    def forward(s, *a, **k): return hook(*a, **{x: y for x, y in k.items() if x != "encoder_hidden_states"}, encoder_hidden_states=k["encoder_hidden_states"])
object.__setattr__(pipe, "unet", W())
#pipe(prompt="pixel art fire mage", num_inference_steps=12, width=1024, height=1024, output_type="latent")
print("---- server-like run")
from backend.app.templates import build_prompt
from diffusers import DPMSolverMultistepScheduler
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
pos, neg = build_prompt("sprite", "fire mage, red robe, staff")
n[0] = 0
pipe(prompt=pos, negative_prompt=neg, num_inference_steps=6, guidance_scale=7, width=1024, height=1024,
     num_images_per_prompt=int(sys.argv[1]) if len(sys.argv) > 1 else 4,
     generator=[torch.Generator("cuda").manual_seed(44 + i) for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 4)], output_type="latent")
