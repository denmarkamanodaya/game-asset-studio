# NCA-GENM study notes

## Phase 0 – Environment
- Blackwell consumer GPUs are compute capability 12.0 (sm_120); software must be built for CUDA ≥ 12.8 to target it.
- The driver's CUDA version (13.5) sets the maximum runtime; wheels built for CUDA 13.4 run on it.
- TensorRT builds a hardware-specific engine (plan) from a network definition. Engines aren't portable across GPU architectures or TensorRT versions.
- Triton is Linux/container-first. On Windows we rebuild its key ideas (model repository, dynamic batching, metrics endpoint) so they can be learned hands-on.
- NVML is the library behind nvidia-smi and DCGM; we export from it directly to Prometheus.
