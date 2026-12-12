# Platform decision: Windows only (no WSL / Ubuntu / Docker)

Decided 2026-12-12 by the user. Checked against package indexes and GitHub release assets that day.

| Planned component | Windows status (checked) | Replacement |
|---|---|---|
| Triton Inference Server | No Windows build. Releases 2.52–2.75 ship Linux zips/containers only; the last Windows zip was a beta from before Blackwell support | FastAPI "mini-Triton": TensorRT runtime + our own dynamic batcher (max batch, queue delay) and a model repository folder, following Triton's design |
| perf_analyzer | Linux SDK only | Own load-test script (concurrency sweep, p50/p95 latency, throughput) |
| TensorRT | ✅ `tensorrt-cu13` 11.5 Windows wheels | — (FP16 + INT8 engines via TensorRT Python API; INT8 calibration via nvidia-modelopt) |
| TensorRT-LLM | Windows deprecated since v0.18, being removed | ONNX Runtime GenAI (CUDA) with an INT4 ONNX model (Phase 3) |
| NeMo Guardrails | ✅ pure Python 0.25 (no annoy / C++ build needed any more) | — |
| Milvus | Linux / Docker only | Chroma 1.5 (Windows wheel) |
| DALI | Linux wheels only (2.4.0 manylinux) | torchvision.transforms.v2 on GPU, structured like a DALI pipeline; DALI concepts covered in STUDY_NOTES |
| DCGM + dcgm-exporter | Linux / datacenter only | NVML exporter (`nvidia-ml-py` + `prometheus-client`) → Prometheus 3.17 → Grafana 13.4 (portable Windows zips in tools/) |
| Nsight Systems | ✅ Windows installer (global install, needs approval) | — |
| Docker Compose | Needs Linux containers | `start.ps1` / `stop.ps1` start and stop processes directly |
