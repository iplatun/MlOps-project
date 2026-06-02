# PyTorch + Kubernetes + GPU Observability

Interview portfolio module covering the full stack: PyTorch model training → Docker containerisation → Kubernetes Jobs → multi-GPU DDP → Prometheus/Grafana observability.

## Module structure

```
pytorch-gpu-k8s/
├── 01-pytorch-basics/       PyTorch CNN, training loop, GPU device handling
├── 02-docker-training/      Containerised training job (env-var config)
├── 03-kubernetes-job/       K8s Job manifests for CPU and GPU nodes
├── 04-distributed-ddp/      Multi-GPU DDP with torchrun + K8s Job
└── 05-observability/        Prometheus metrics + Grafana dashboard + DCGM
```

## Learning path

```
01 → Master PyTorch basics on your laptop (CPU is fine)
02 → Package the job in Docker, run with --gpus all
03 → Deploy to Kubernetes as a Job, add GPU node selector
04 → Scale to multi-GPU with DDP, learn torchrun + NCCL
05 → Add Prometheus metrics + Grafana dashboard
```

## Prerequisites

| Tool | Minimum version |
|---|---|
| Python | 3.10+ |
| PyTorch | 2.2.0 |
| Docker | 24+ |
| kubectl | 1.28+ |
| CUDA (optional) | 12.1 |

## Skills demonstrated

- **PyTorch**: model definition, training/eval loop, checkpointing, DDP
- **Docker**: CUDA base images, volume mounts, env-var config
- **Kubernetes**: Jobs, GPU resource requests, PVCs, node selectors, tolerations
- **Observability**: Prometheus custom metrics, `nvidia-smi` / DCGM exporter, Grafana dashboards
- **NVIDIA GPU**: device plugin, DCGM, GPU utilisation / memory / temperature alerting

## Quick start (no GPU required)

```bash
cd 01-pytorch-basics
pip install -r requirements.txt
python train_mnist.py --epochs 3
```
