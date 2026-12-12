"""Windows-side GPU exporter (NVML -> Prometheus) on 127.0.0.1:9401.
DCGM is Linux-only; this exports the same core fields from NVML, the library under nvidia-smi and DCGM."""
import time

import pynvml as N
from prometheus_client import Gauge, start_http_server

N.nvmlInit()
H = N.nvmlDeviceGetHandleByIndex(0)
NAME = N.nvmlDeviceGetName(H)
NAME = NAME.decode() if isinstance(NAME, bytes) else NAME
L = ["gpu", "name"]
g = {k: Gauge(f"gpu_{k}", d, L) for k, d in {
    "utilization_percent": "GPU (SM) utilisation %", "mem_utilization_percent": "Memory controller utilisation %",
    "memory_used_bytes": "Framebuffer memory used", "memory_total_bytes": "Framebuffer memory total",
    "power_watts": "Board power draw", "temperature_celsius": "GPU temperature",
    "sm_clock_mhz": "SM clock", "mem_clock_mhz": "Memory clock", "pcie_tx_kbps": "PCIe TX throughput",
    "pcie_rx_kbps": "PCIe RX throughput"}.items()}


def sample():
    u = N.nvmlDeviceGetUtilizationRates(H); m = N.nvmlDeviceGetMemoryInfo(H)
    vals = {"utilization_percent": u.gpu, "mem_utilization_percent": u.memory, "memory_used_bytes": m.used,
            "memory_total_bytes": m.total, "power_watts": N.nvmlDeviceGetPowerUsage(H) / 1000,
            "temperature_celsius": N.nvmlDeviceGetTemperature(H, N.NVML_TEMPERATURE_GPU),
            "sm_clock_mhz": N.nvmlDeviceGetClockInfo(H, N.NVML_CLOCK_SM),
            "mem_clock_mhz": N.nvmlDeviceGetClockInfo(H, N.NVML_CLOCK_MEM),
            "pcie_tx_kbps": N.nvmlDeviceGetPcieThroughput(H, N.NVML_PCIE_UTIL_TX_BYTES),
            "pcie_rx_kbps": N.nvmlDeviceGetPcieThroughput(H, N.NVML_PCIE_UTIL_RX_BYTES)}
    for k, v in vals.items():
        g[k].labels("0", NAME).set(v)


if __name__ == "__main__":
    start_http_server(9401, addr="127.0.0.1")
    while True:
        try:
            sample()
        except N.NVMLError:
            pass
        time.sleep(1)
