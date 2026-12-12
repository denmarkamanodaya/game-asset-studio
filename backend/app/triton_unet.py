"""A drop-in replacement for the diffusers U-Net that runs each denoising step on Triton.

The SDXL pipeline keeps the text encoders, scheduler and VAE in PyTorch on Windows; only the U-Net
(~95 % of the compute) runs as a TensorRT engine inside the Triton container."""
from types import SimpleNamespace

import numpy as np
import torch
import tritonclient.grpc as grpcclient

from .settings import TRITON_GRPC, USE_TRITON, vram_profile


class TritonUNet(torch.nn.Module):
    def __init__(self, config, add_embed_in_features: int, model_name: str, url: str = TRITON_GRPC):
        super().__init__()
        self.config = config
        self.add_embedding = SimpleNamespace(linear_1=SimpleNamespace(in_features=add_embed_in_features))
        self.model_name = model_name
        self.client = grpcclient.InferenceServerClient(url)
        self.register_buffer("_anchor", torch.zeros(1, dtype=torch.float16, device="cuda"))
        self.calls = 0
        self.rpc_ms = 0.0

    @property
    def dtype(self):
        return torch.float16

    @property
    def device(self):
        return self._anchor.device

    def forward(self, sample, timestep, encoder_hidden_states, timestep_cond=None, cross_attention_kwargs=None,
                added_cond_kwargs=None, return_dict=False, **_):
        import time
        b = sample.shape[0]
        t = timestep if torch.is_tensor(timestep) else torch.tensor(timestep)
        t = t.to(torch.float32).reshape(-1).expand(b).reshape(b, 1)
        arrays = {
            "sample": sample.to(torch.float16),
            "timestep": t,
            "encoder_hidden_states": encoder_hidden_states.to(torch.float16),
            "text_embeds": added_cond_kwargs["text_embeds"].to(torch.float16),
            "time_ids": added_cond_kwargs["time_ids"].to(torch.float16),
        }
        inputs = []
        for name, x in arrays.items():
            a = np.ascontiguousarray(x.detach().cpu().numpy())
            i = grpcclient.InferInput(name, list(a.shape), "FP16" if a.dtype == np.float16 else "FP32")
            i.set_data_from_numpy(a); inputs.append(i)
        t0 = time.perf_counter()
        res = self.client.infer(self.model_name, inputs, outputs=[grpcclient.InferRequestedOutput("latent")])
        self.rpc_ms += (time.perf_counter() - t0) * 1000; self.calls += 1
        out = torch.from_numpy(res.as_numpy("latent")).to(sample.device)
        return (out,) if not return_dict else SimpleNamespace(sample=out)


def triton_ready(url: str = TRITON_GRPC) -> bool:
    if not USE_TRITON or vram_profile() == "low":
        return False
    try:
        return grpcclient.InferenceServerClient(url).is_server_ready()
    except Exception:
        return False


def model_ready(name: str, url: str = TRITON_GRPC) -> bool:
    try:
        return grpcclient.InferenceServerClient(url).is_model_ready(name)
    except Exception:
        return False


UNET_MODELS = ("unet_fp16", "unet_int8")


def ensure_only(name: str | None, url: str = TRITON_GRPC):
    """Keep exactly one U-Net engine resident (FP16 5.2 GB, INT8 2.6 GB): with both loaded plus the PyTorch text
    encoders/VAE, 16 GB is exceeded and Windows spills to shared memory (3x slower). Uses explicit model control."""
    c = grpcclient.InferenceServerClient(url)
    for m in UNET_MODELS:
        if m != name and c.is_model_ready(m):
            c.unload_model(m)
    if name and not c.is_model_ready(name):
        c.load_model(name)
