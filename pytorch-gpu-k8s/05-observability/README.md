# 05 — GPU Observability: Prometheus + Grafana + NVIDIA

**Goal:** Expose training metrics and NVIDIA GPU metrics to Prometheus and visualise them in Grafana.

## Architecture

```
Training container
  └── metrics_exporter.py  →  :8000/metrics  →  Prometheus  →  Grafana
        └── nvidia-smi poll (GPU util, mem, temp, power)
```

For production on K8s, replace the `nvidia-smi` polling with the
**NVIDIA DCGM Exporter** DaemonSet (port 9400) — it's more efficient and
exposes 100+ GPU metrics.

## Local dev (Docker Compose)

```bash
# From this directory
docker compose up

# Open Grafana at http://localhost:3000  (admin/admin)
# Open Prometheus at http://localhost:9090
```

## Use the exporter in your training script

```python
import metrics_exporter

metrics_exporter.start(port=8000)   # starts HTTP server + nvidia-smi thread

# Inside your training loop:
metrics_exporter.record_epoch(
    epoch=epoch,
    train_loss=train_loss,
    val_acc=val_acc,
    throughput=samples_per_second,
)
```

## Production K8s setup

1. Deploy **NVIDIA DCGM Exporter** as a DaemonSet on GPU nodes:
   ```bash
   helm repo add gpu-helm-charts https://nvidia.github.io/dcgm-exporter/helm-charts
   helm install dcgm-exporter gpu-helm-charts/dcgm-exporter
   ```

2. Add a `ServiceMonitor` (if using Prometheus Operator) pointing at port 9400.

3. Import `grafana/dashboard.json` into your Grafana instance.

## Metrics reference

| Metric | Source | Description |
|---|---|---|
| `pytorch_train_loss` | training script | Loss per epoch |
| `pytorch_val_accuracy` | training script | Val accuracy per epoch |
| `pytorch_throughput_samples_per_sec` | training script | Training speed |
| `nvidia_gpu_utilization_percent` | nvidia-smi / DCGM | GPU compute % |
| `nvidia_gpu_memory_used_mb` | nvidia-smi / DCGM | VRAM used |
| `nvidia_gpu_temperature_celsius` | nvidia-smi / DCGM | Temp (alert at 85°C) |
| `nvidia_gpu_power_draw_watts` | nvidia-smi / DCGM | Power consumption |

## Interview talking points
- How does Prometheus scrape work (pull vs push)?
- Why is DCGM Exporter preferred over `nvidia-smi` polling at scale?
- How would you set up an alert when GPU temperature exceeds 85°C?
- What's the difference between a Gauge and a Counter in Prometheus?
