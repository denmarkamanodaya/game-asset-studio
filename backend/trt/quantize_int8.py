"""INT8 post-training quantisation of the SDXL U-Net with NVIDIA ModelOpt, then ONNX export with Q/DQ nodes.
Run with the .venv python from ANY folder except the project root:
    python backend/trt/quantize_int8.py [--n 24] [--steps 20]
Output: models/onnx/unet_int8/model.onnx (+ model.onnx.data)."""
import argparse
import copy
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

import modelopt.torch.opt as mto  # noqa: E402
import modelopt.torch.quantization as mtq  # noqa: E402
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLPipeline  # noqa: E402

from backend.app.templates import build_prompt  # noqa: E402
from export_unet import UNetIO, make_mixed_precision  # noqa: E402

SUBJECTS = {
    "sprite": ["fire mage, red robe, staff", "knight in silver armor with sword", "green-hooded archer",
               "white mage with healing staff", "thief with daggers", "monk with bare fists", "dragoon with spear",
               "black mage with pointed hat"],
    "icon": ["flaming sword", "blue healing potion", "golden key", "wooden shield", "magic scroll", "red gem"],
    "tile": ["grassy meadow", "stone dungeon floor", "sandy desert", "shallow water"],
    "backdrop": ["volcanic cave with lava", "snowy mountain pass", "dark forest", "castle throne room",
                 "ocean shore at sunset", "crystal cavern"],
}
SIZES = {"sprite": (1024, 1024), "icon": (1024, 1024), "tile": (1024, 1024), "backdrop": (1152, 1008)}
EXCLUDE = ["*time_embedding*", "*time_emb_proj*", "*add_embedding*", "*conv_in*", "*conv_out*", "*proj_out*"]


def int8_config():
    cfg = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    cfg["quant_cfg"] += [{"quantizer_name": p, "enable": False} for p in EXCLUDE]
    cfg["algorithm"] = "max"
    return cfg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=24); ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args()
    out = ROOT / "models" / "onnx" / "unet_int8"; out.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKL.from_pretrained(ROOT / "models" / "sdxl-vae-fp16-fix", torch_dtype=torch.float16)
    pipe = StableDiffusionXLPipeline.from_pretrained(ROOT / "models" / "sdxl-base-1.0", vae=vae,
                                                     torch_dtype=torch.float16, variant="fp16").to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    jobs = [(t, s) for t, ss in SUBJECTS.items() for s in ss][: a.n]

    def forward_loop(unet):
        for i, (t, s) in enumerate(jobs):
            pos, neg = build_prompt(t, s)
            w, h = SIZES[t]
            pipe(prompt=pos, negative_prompt=neg, num_inference_steps=a.steps, guidance_scale=7.0, width=w,
                 height=h, generator=torch.Generator("cuda").manual_seed(1000 + i), output_type="latent")
            print(f"  calib {i + 1}/{len(jobs)} {t}: {s}", flush=True)

    t0 = time.perf_counter()
    with torch.inference_mode():
        mtq.quantize(pipe.unet, int8_config(), forward_loop)
    print(f"calibrated in {time.perf_counter() - t0:.0f} s")
    mtq.print_quant_summary(pipe.unet) if hasattr(mtq, "print_quant_summary") else None
    mto.save(pipe.unet, str(out / "unet_int8_modelopt.pt"))

    m = UNetIO(make_mixed_precision(pipe.unet)).eval()   # same FP32 norm islands as the FP16 engine
    B = 2
    args = (torch.randn(B, 4, 128, 128, device="cuda", dtype=torch.float16),
            torch.full((B,), 999.0, device="cuda", dtype=torch.float32),
            torch.randn(B, 77, 2048, device="cuda", dtype=torch.float16),
            torch.randn(B, 1280, device="cuda", dtype=torch.float16),
            torch.randn(B, 6, device="cuda", dtype=torch.float16))
    names = ["sample", "timestep", "encoder_hidden_states", "text_embeds", "time_ids"]
    dyn = {"sample": {0: "B", 2: "H", 3: "W"}, "timestep": {0: "B"}, "encoder_hidden_states": {0: "B"},
           "text_embeds": {0: "B"}, "time_ids": {0: "B"}, "latent": {0: "B", 2: "H", 3: "W"}}
    tmp = out / "tmp"; tmp.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    with torch.inference_mode():
        torch.onnx.export(m, args, str(tmp / "model.onnx"), input_names=names, output_names=["latent"],
                          dynamic_axes=dyn, opset_version=19, dynamo=False, do_constant_folding=True)
    import onnx
    model = onnx.load(str(tmp / "model.onnx"))
    onnx.save_model(model, str(out / "model.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="model.onnx.data", size_threshold=1024)
    ops = {}
    for n in model.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"exported in {time.perf_counter() - t0:.0f} s; QuantizeLinear={ops.get('QuantizeLinear', 0)} "
          f"DequantizeLinear={ops.get('DequantizeLinear', 0)} nodes={len(model.graph.node)}")
    print("NOTE: delete", tmp, "after checking (fragmented copy of the same weights)")


if __name__ == "__main__":
    main()
