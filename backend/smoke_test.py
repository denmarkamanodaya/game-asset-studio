import torch, time
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0), "cc", torch.cuda.get_device_capability(0), "bf16", torch.cuda.is_bf16_supported())
a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16); torch.cuda.synchronize(); t = time.time()
for _ in range(50): a @ a
torch.cuda.synchronize(); print(f"fp16 matmul TFLOPS ~{50*2*4096**3/(time.time()-t)/1e12:.0f}")
import tensorrt as trt
log = trt.Logger(trt.Logger.WARNING); b = trt.Builder(log); n = b.create_network(0)
x = n.add_input("x", trt.float16, (1, 64)); r = n.add_activation(x, trt.ActivationType.RELU); n.mark_output(r.get_output(0))
cfg = b.create_builder_config(); eng = b.build_serialized_network(n, cfg)
print("tensorrt", trt.__version__, "engine built:", eng is not None and eng.nbytes > 0)
import pynvml; pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0); m = pynvml.nvmlDeviceGetMemoryInfo(h)
print("nvml driver", pynvml.nvmlSystemGetDriverVersion(), f"vram used {m.used/2**30:.1f}/{m.total/2**30:.1f} GiB")
import diffusers, transformers, nemoguardrails, chromadb, fastapi, modelopt, onnx
print("diffusers", diffusers.__version__, "transformers", transformers.__version__, "guardrails", nemoguardrails.__version__, "chroma", chromadb.__version__, "modelopt", modelopt.__version__, "onnx", onnx.__version__)
