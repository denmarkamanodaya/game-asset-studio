"""Compare the Triton U-Net against PyTorch on identical inputs (run with the .venv python)."""
import sys
from pathlib import Path

import numpy as np
import torch
import tritonclient.grpc as g
from diffusers import UNet2DConditionModel

ROOT = Path(__file__).resolve().parents[2]
model = sys.argv[1] if len(sys.argv) > 1 else "unet_fp16"
unet = UNet2DConditionModel.from_pretrained(ROOT / "models/sdxl-base-1.0", subfolder="unet", torch_dtype=torch.float16,
                                            variant="fp16").to("cuda").eval()
cl = g.InferenceServerClient("127.0.0.1:8101")
torch.manual_seed(0)
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ehs = torch.randn(B, 77, 2048, device="cuda", dtype=torch.float16) * 0.5
te = torch.randn(B, 1280, device="cuda", dtype=torch.float16) * 0.5
tid = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]] * B, device="cuda", dtype=torch.float16)
for tstep in (999.0, 500.0, 50.0):
    x = torch.randn(B, 4, 128, 128, device="cuda", dtype=torch.float16)
    ts = torch.full((B,), tstep, device="cuda")
    with torch.inference_mode():
        ref = unet(x, ts, encoder_hidden_states=ehs, added_cond_kwargs={"text_embeds": te, "time_ids": tid}).sample
    ins = []
    for n, a in [("sample", x), ("timestep", ts.reshape(B, 1)), ("encoder_hidden_states", ehs), ("text_embeds", te), ("time_ids", tid)]:
        a = a.cpu().numpy(); i = g.InferInput(n, list(a.shape), "FP16" if a.dtype == np.float16 else "FP32"); i.set_data_from_numpy(a); ins.append(i)
    out = torch.from_numpy(cl.infer(model, ins).as_numpy("latent")).cuda().float()
    r = ref.float()
    print(f"t={tstep:5.0f}  ref std {r.std():.3f}  trt std {out.std():.3f}  max|diff| {(r-out).abs().max():.3f}  "
          f"rel err {((r-out).norm()/r.norm()):.4f}  cos {torch.nn.functional.cosine_similarity(r.flatten(), out.flatten(), 0):.4f}")
