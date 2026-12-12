"""Export the SDXL U-Net (fp16) to ONNX with dynamic batch and latent size.
Run from project root with the .venv python: backend/trt/export_unet.py
Output: models/onnx/unet_fp16/model.onnx (+ external weight file, ~5 GB)."""
import sys
import time
from pathlib import Path

import torch
from diffusers import UNet2DConditionModel

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models" / "onnx" / ("unet_mixed_attn32" if "--fp32-attention" in sys.argv else "unet_mixed")


def make_mixed_precision(unet, fp32_attention: bool = False):
    """FP16 weights and matmuls, but FP32 where FP16 loses accuracy: GroupNorm/LayerNorm statistics and the
    attention scores + softmax. TensorRT 11 networks are strongly typed (precision comes from the ONNX types),
    and an all-FP16 graph gave 2-5 % error per step, which CFG (x7) amplified into broken images.
    fp32_attention=True also upcasts attention, but that blocks TensorRT's fused (flash) attention and was 8x slower;
    the fused kernel already accumulates in FP32, so norms-only is the default."""
    import torch.nn.functional as F
    from diffusers.models.attention_processor import Attention, AttnProcessor

    def gn_forward(self, x):
        return F.group_norm(x.float(), self.num_groups, self.weight.float() if self.weight is not None else None,
                            self.bias.float() if self.bias is not None else None, self.eps).to(x.dtype)

    def ln_forward(self, x):
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float() if self.weight is not None else None,
                            self.bias.float() if self.bias is not None else None, self.eps).to(x.dtype)

    n = {"gn": 0, "ln": 0, "attn": 0}
    for m in unet.modules():
        if isinstance(m, torch.nn.GroupNorm):
            m.forward = gn_forward.__get__(m); n["gn"] += 1
        elif isinstance(m, torch.nn.LayerNorm):
            m.forward = ln_forward.__get__(m); n["ln"] += 1
        elif fp32_attention and isinstance(m, Attention):
            m.upcast_attention = True; m.upcast_softmax = True; m.set_processor(AttnProcessor()); n["attn"] += 1
    print("fp32 islands:", n)
    return unet


class UNetIO(torch.nn.Module):
    """Plain tensor in / tensor out, the signature Triton serves."""
    def __init__(self, unet):
        super().__init__(); self.unet = unet

    def forward(self, sample, timestep, encoder_hidden_states, text_embeds, time_ids):
        return self.unet(sample, timestep, encoder_hidden_states=encoder_hidden_states,
                         added_cond_kwargs={"text_embeds": text_embeds, "time_ids": time_ids},
                         return_dict=False)[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    unet = UNet2DConditionModel.from_pretrained(ROOT / "models" / "sdxl-base-1.0", subfolder="unet",
                                                torch_dtype=torch.float16, variant="fp16").to("cuda").eval()
    m = UNetIO(make_mixed_precision(unet, "--fp32-attention" in sys.argv))
    B = 2
    args = (torch.randn(B, 4, 128, 128, device="cuda", dtype=torch.float16),
            torch.full((B,), 999.0, device="cuda", dtype=torch.float32),
            torch.randn(B, 77, 2048, device="cuda", dtype=torch.float16),
            torch.randn(B, 1280, device="cuda", dtype=torch.float16),
            torch.randn(B, 6, device="cuda", dtype=torch.float16))
    names = ["sample", "timestep", "encoder_hidden_states", "text_embeds", "time_ids"]
    dyn = {"sample": {0: "B", 2: "H", 3: "W"}, "timestep": {0: "B"}, "encoder_hidden_states": {0: "B"},
           "text_embeds": {0: "B"}, "time_ids": {0: "B"}, "latent": {0: "B", 2: "H", 3: "W"}}
    t = time.perf_counter()
    tmp = OUT / "tmp"; tmp.mkdir(exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(m, args, str(tmp / "model.onnx"), input_names=names, output_names=["latent"],
                          dynamic_axes=dyn, opset_version=18, dynamo=False, do_constant_folding=True)
    print(f"exported in {time.perf_counter() - t:.0f} s")
    import onnx
    model = onnx.load(str(tmp / "model.onnx"))
    onnx.save_model(model, str(OUT / "model.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="model.onnx.data", size_threshold=1024)
    print("NOTE: delete", tmp, "(fragmented copy of the same weights)")
    print("inputs:", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input])
    print("nodes:", len(model.graph.node))


if __name__ == "__main__":
    sys.exit(main())
