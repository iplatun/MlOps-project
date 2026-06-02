"""
Prometheus metrics exporter for PyTorch GPU training.

Exposes training metrics (loss, accuracy, throughput) and NVIDIA GPU
metrics (utilisation, memory, temperature) on :8000/metrics.

Usage:
    python metrics_exporter.py &
    # then start your training script
"""

import subprocess
import time
import threading

from prometheus_client import Gauge, Counter, start_http_server


# --- Training metrics (your training loop calls these) ---
TRAIN_LOSS = Gauge("pytorch_train_loss", "Training loss per epoch", ["epoch"])
VAL_ACCURACY = Gauge("pytorch_val_accuracy", "Validation accuracy", ["epoch"])
SAMPLES_PER_SEC = Gauge("pytorch_throughput_samples_per_sec", "Training throughput")
EPOCHS_TOTAL = Counter("pytorch_epochs_total", "Total epochs completed")

# --- GPU metrics (polled from nvidia-smi) ---
GPU_UTILIZATION = Gauge("nvidia_gpu_utilization_percent", "GPU utilisation %", ["gpu_index"])
GPU_MEMORY_USED = Gauge("nvidia_gpu_memory_used_mb", "GPU memory used (MiB)", ["gpu_index"])
GPU_MEMORY_TOTAL = Gauge("nvidia_gpu_memory_total_mb", "GPU memory total (MiB)", ["gpu_index"])
GPU_TEMPERATURE = Gauge("nvidia_gpu_temperature_celsius", "GPU temperature (°C)", ["gpu_index"])
GPU_POWER_DRAW = Gauge("nvidia_gpu_power_draw_watts", "GPU power draw (W)", ["gpu_index"])


def poll_nvidia_smi(interval: float = 5.0):
    """Background thread that reads nvidia-smi every `interval` seconds."""
    query = (
        "index,utilization.gpu,memory.used,memory.total,"
        "temperature.gpu,power.draw"
    )
    cmd = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    while True:
        try:
            out = subprocess.check_output(cmd, text=True)
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                idx = parts[0]
                GPU_UTILIZATION.labels(gpu_index=idx).set(float(parts[1]))
                GPU_MEMORY_USED.labels(gpu_index=idx).set(float(parts[2]))
                GPU_MEMORY_TOTAL.labels(gpu_index=idx).set(float(parts[3]))
                GPU_TEMPERATURE.labels(gpu_index=idx).set(float(parts[4]))
                # power.draw may read "N/A" on some cards
                try:
                    GPU_POWER_DRAW.labels(gpu_index=idx).set(float(parts[5]))
                except ValueError:
                    pass
        except FileNotFoundError:
            pass  # nvidia-smi not available (CPU-only machine)
        except Exception as exc:
            print(f"[metrics_exporter] nvidia-smi error: {exc}")
        time.sleep(interval)


def record_epoch(epoch: int, train_loss: float, val_acc: float, throughput: float):
    """Call this from your training loop after each epoch."""
    TRAIN_LOSS.labels(epoch=str(epoch)).set(train_loss)
    VAL_ACCURACY.labels(epoch=str(epoch)).set(val_acc)
    SAMPLES_PER_SEC.set(throughput)
    EPOCHS_TOTAL.inc()


def start(port: int = 8000, poll_interval: float = 5.0):
    start_http_server(port)
    print(f"[metrics_exporter] Prometheus metrics on :{port}/metrics")
    t = threading.Thread(target=poll_nvidia_smi, args=(poll_interval,), daemon=True)
    t.start()


if __name__ == "__main__":
    start()
    # Keep alive for standalone testing
    while True:
        time.sleep(60)
