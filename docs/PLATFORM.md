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

## Verified 2026-12-12 (after reboot)
- `docker run --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi` sees the RTX 5080 (driver 621.40, compute capability 12.0).
- `nvcr.io/nvidia/tritonserver:26.11-py3` (Triton 2.75.0, 26.8 GB unpacked) starts on the GPU: CUDA memory pool on device 0,
  GPU metrics on :8002, ready in < 2 s with an empty model repository (`serving/model_repository`, explicit model control).
  The log line `CudaDriverHelper has not been initialized` is a known harmless message under WSL2.
- Ports used in tests: Triton HTTP 127.0.0.1:8100, metrics 127.0.0.1:8102 (8000 is the FastAPI app, 8080 is Strata).

## Phase 2 findings (2026-12-12)
- DCGM exporter 4.5.2 runs under Docker Desktop/WSL2 and reports device fields (util, power, clocks, FB memory,
  energy). Profiling fields (DCGM_FI_PROF_*) are not available under WSL2. The NVML exporter on Windows stays as a
  second source.
- perf_analyzer: installed with pip (`perf-analyzer` 2.61) inside a throwaway Triton container on the server's
  network namespace, so the multi-GB SDK image is not needed.
- The Triton model repository folder was renamed `triton/` -> `serving/`: a folder named `triton` in the project root
  shadowed the `triton` Python package (torch._dynamo imports it) for scripts started from the root.
- Bind-mounted engines load at ~120 MB/s from the Windows file system (5 GB plan ≈ 40 s).

## Phase 3 findings (2026-12-12)
- TensorRT-LLM ships only in `tritonserver:<ver>-trtllm-python-py3`; newest tag 26.07 (Triton 2.71, TRT-LLM 1.2.1,
  TensorRT 10.14). Runs as a second container next to the 26.11 SDXL server.
- INT4 weight-only and INT4-AWQ fail to build on the RTX 5080: "SM120 GEMM only supports nvfp4". Used NVFP4.
- Triton's OpenAI frontend + TensorRT-LLM needs orchestrator mode (`TRTLLM_ORCHESTRATOR=1`); in leader mode MPI
  aborts the Python process right after the models load. `--enable-kserve-frontends` also aborted the process in
  26.07 (traceback hidden by mpi4py's excepthook), so only the OpenAI API (:9000) is exposed.
- Git Bash rewrites `/work/...` arguments to Windows paths for `docker run`: prefix with `MSYS_NO_PATHCONV=1`.
- `hf download --exclude "*.bin"` is taken as a file name on Windows (lock-file error): list files explicitly.

## Phase 4 findings (2026-12-12)
- DALI has no Windows build; the Triton 26.11 container already contains DALI 2.4.0 (`import nvidia.dali` works),
  so preprocessing runs there with the project bind-mounted. NVML CPU-affinity warnings under WSL2 are harmless.
- LoRA training runs natively on Windows (PyTorch 2.15 cu134, BF16 on sm_120) at 1.13 s/step; stop the Triton and
  LLM containers first (they hold ~11 GB).

## Project moved (2026-12-12)
The project moved from `C:\asset-studio` to `C:\Users\Denmark Daya\Projects\asset-studio` (all projects live under `C:\Users\Denmark Daya\Projects`).
- Docker Desktop disk images moved with it (`docker\wsl`): WSL distro `docker-desktop` BasePath updated (HKCU Lxss) and
  `CustomWslDistroDir` set in `%APPDATA%\Docker\settings-store.json`. `C:\ProgramData\DockerDesktop\install-settings.json`
  still names the old default (admin-only file; the user setting overrides it).
- uv venv: the `cpython-3.12` junction in `tools\python` and the `.venv\Scripts\python.exe` launcher embed absolute paths;
  both were recreated, and packages with console scripts were reinstalled (`--no-deps`). Package list:
  `requirements.lock.txt`.
- The path contains a space: quote it in `docker run -v "...:/work"`.
