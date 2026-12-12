"""Build the INT8 ONNX by inserting Q/DQ nodes into the mixed-precision FP16 graph, using the amax values that
NVIDIA ModelOpt calibrated on real SDXL runs (models/onnx/unet_int8/unet_int8_modelopt.pt).

Why not ModelOpt's own export: its fake-quant CUDA extension needs a C++ toolchain to JIT-compile on Windows, and the
CPU fallback segfaulted during torch.onnx tracing. The result here is the same explicit-quantisation format:
  activations: x -> QuantizeLinear(scale=amax/127) -> DequantizeLinear -> Conv/MatMul      (per tensor)
  weights:     int8 initializer -> DequantizeLinear(per-channel scale)  -> Conv/MatMul      (per output channel)
TensorRT fuses each DQ -> Conv/MatMul <- DQ pattern into an INT8 kernel.
Run with the .venv python from backend/trt:  python insert_qdq.py"""
import re
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "models/onnx/unet_mixed/model.onnx"
CKPT = ROOT / "models/onnx/unet_int8/unet_int8_modelopt.pt"
DST = ROOT / "models/onnx/unet_int8/model.onnx"


# Layers kept in FP16. attn2.to_k / attn2.to_v read the CLIP text embeddings, whose outliers reach |x| ~ 854 while
# typical values are ~1: a per-tensor INT8 scale (854/127 = 6.7 per step) rounds almost every value to 0 and the
# prompt is lost (first INT8 build produced grey, off-prompt images). They only process 77 tokens, so cost is tiny.
EXCLUDE = [r"attn2\.to_k$", r"attn2\.to_v$"]


def node_prefix(module_path: str) -> str:
    out = []
    for tok in module_path.split("."):
        if tok.isdigit() and out:
            out[-1] += "." + tok
        else:
            out.append(tok)
    return "/unet/" + "/".join(out) + "/"


def main():
    t0 = time.perf_counter()
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["model_state_dict"]
    amax = {}
    for k, v in sd.items():
        m = re.match(r"(.+)\.(input|weight)_quantizer\._amax$", k)
        if m:
            amax.setdefault(m.group(1), {})[m.group(2)] = v.float().numpy()
    mods = {k: v for k, v in amax.items() if "input" in v and "weight" in v
            and not any(re.search(p, k) for p in EXCLUDE)}
    print(f"{len(mods)} quantised layers in checkpoint")

    model = onnx.load(str(SRC))
    g = model.graph
    for op in model.opset_import:
        if op.domain in ("", "ai.onnx"):
            op.version = max(op.version, 19)        # QuantizeLinear with FP16 scales needs opset 19
    inits = {i.name: i for i in g.initializer}
    by_prefix = {}
    for n in g.node:
        if n.op_type in ("Conv", "MatMul", "Gemm"):
            by_prefix.setdefault(n.name.rsplit("/", 1)[0] + "/", []).append(n)
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    new_nodes, act_cache, done, missing = [], {}, 0, []
    for path, a in mods.items():
        cands = [n for n in by_prefix.get(node_prefix(path), []) if any(i in inits for i in n.input[1:2])]
        if len(cands) != 1:
            missing.append(path); continue
        n = cands[0]
        w_name = n.input[1]; W = numpy_helper.to_array(inits[w_name]).astype(np.float32)
        wa = np.maximum(a["weight"].reshape(-1), 1e-8)
        if n.op_type == "Conv":
            axis, shape = 0, (-1, 1, 1, 1)
        elif n.op_type == "MatMul":      # torch Linear exported as x @ W^T: initializer is [in, out]
            axis, shape = 1, (1, -1)
        else:                            # Gemm: weight [out, in] if transB
            tb = next((at.i for at in n.attribute if at.name == "transB"), 0)
            axis, shape = (0, (-1, 1)) if tb else (1, (1, -1))
        if W.shape[axis] != wa.size:
            missing.append(path + " (shape)"); continue
        s = (wa / 127.0).astype(np.float32)
        Wq = np.clip(np.round(W / s.reshape(shape)), -127, 127).astype(np.int8)
        base = path.replace(".", "_")
        g.initializer.extend([numpy_helper.from_array(Wq, base + "_w_int8"),
                              numpy_helper.from_array(s.astype(np.float16), base + "_w_scale"),
                              numpy_helper.from_array(np.zeros(s.size, np.int8), base + "_w_zp")])
        new_nodes.append(helper.make_node("DequantizeLinear", [base + "_w_int8", base + "_w_scale", base + "_w_zp"],
                                          [base + "_w_dq"], name=base + "/w_DQ", axis=axis))
        n.input[1] = base + "_w_dq"
        if len(consumers.get(w_name, [])) == 1:
            g.initializer.remove(inits[w_name])
        x = n.input[0]; ia = float(max(np.max(a["input"]), 1e-6))
        key = (x, round(ia, 6))
        if key not in act_cache:
            q = f"{base}_x"
            g.initializer.extend([numpy_helper.from_array(np.array(ia / 127.0, np.float16), q + "_scale"),
                                  numpy_helper.from_array(np.array(0, np.int8), q + "_zp")])
            new_nodes += [helper.make_node("QuantizeLinear", [x, q + "_scale", q + "_zp"], [q + "_q"], name=q + "/Q"),
                          helper.make_node("DequantizeLinear", [q + "_q", q + "_scale", q + "_zp"], [q + "_dq"], name=q + "/DQ")]
            act_cache[key] = q + "_dq"
        n.input[0] = act_cache[key]
        done += 1
    # Q/DQ nodes must precede their consumers: put them first (their inputs are graph tensors produced earlier
    # or initializers), then topologically sort.
    nodes = list(g.node) + new_nodes
    produced = {i.name for i in g.input} | {i.name for i in g.initializer} | {""}
    order, pending = [], nodes
    while pending:
        nxt = []
        for n in pending:
            if all(i in produced for i in n.input):
                order.append(n); produced.update(n.output)
            else:
                nxt.append(n)
        if len(nxt) == len(pending):
            raise RuntimeError(f"cannot sort {len(nxt)} nodes, e.g. {nxt[0].name}")
        pending = nxt
    del g.node[:]; g.node.extend(order)
    print(f"quantised {done} layers ({len(act_cache)} shared activation Q/DQ pairs); unmatched {len(missing)}: {missing[:5]}")
    onnx.save_model(model, str(DST), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="model.onnx.data", size_threshold=1024)
    print(f"saved {DST} in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
