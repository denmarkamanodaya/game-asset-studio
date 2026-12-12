# Platform: Windows host + Docker Desktop for Linux-only NVIDIA tools

Goal (set by the user 2026-12-12): run as many NCA-GENM topics as possible on Windows. Docker Desktop
(WSL2 backend, its own internal distro, no Ubuntu) is used only where an NVIDIA tool is Linux-only.

| Component | Where it runs | Why |
|---|---|---|
| FastAPI backend, React UI, pixel post-processor | Windows (.venv, Node) | native |
| PyTorch / diffusers SDXL, LoRA training (BF16, AdamW) | Windows (.venv, torch 2.15 cu134) | native |
| ONNX export, TensorRT engine builds (FP16/INT8) | Windows (TensorRT 11.5), and inside the Triton container if versions must match | engines are tied to one TensorRT version: build them with the TensorRT version that serves them |
| Triton Inference Server + perf_analyzer | Docker (NGC tritonserver 26.11-py3 + -sdk) | no Windows build since before Blackwell |
| TensorRT-LLM on Triton | Docker (NGC 26.x trtllm-python-py3) | Windows support deprecated in v0.18 |
| DALI | Docker (NGC image) or inside the Triton DALI backend | Linux wheels only |
| DCGM exporter | Docker, with an NVML exporter on Windows as fallback | DCGM is Linux-only; under WSL2 it may not show every field |
| Milvus | Docker (standalone), Chroma as fallback | Linux images |
| NeMo Guardrails, Chroma | Windows (.venv) | pure Python / Windows wheel |
| Prometheus 3.17, Grafana 13.4 | Windows portable (tools/) | native binaries |
| Nsight Systems 2026.5.2 | Windows portable (tools/, from NVIDIA CUDA redist zip) | no install needed |
| Orchestration | start.ps1 / stop.ps1 + docker compose for the containers | |

Docker Desktop 4.102 installed with `--backend=wsl-2 --wsl-default-data-root=C:\asset-studio\docker\wsl`.
WSL 3.0.5 platform installed with `--no-distribution`.
