# 02 — Containerised Training

**Goal:** Package a PyTorch training job into a Docker image that reads config from env vars — the standard pattern for Kubernetes Jobs.

## What you'll learn
- Multi-stage Docker image with `pytorch/pytorch` base
- Config via environment variables (not argparse) for K8s compatibility
- Volume mounts for data and model artefacts

## Build & Run

```bash
# Build
docker build -t pytorch-mnist:local .

# CPU run
docker run --rm \
  -v $(pwd)/data:/data \
  -v $(pwd)/model:/model \
  -e EPOCHS=5 \
  pytorch-mnist:local

# GPU run (requires nvidia-container-toolkit)
docker run --rm --gpus all \
  -v $(pwd)/data:/data \
  -v $(pwd)/model:/model \
  -e EPOCHS=10 -e BATCH_SIZE=256 \
  pytorch-mnist:local
```

## Push to a registry

```bash
docker tag pytorch-mnist:local your-registry/pytorch-mnist:v1
docker push your-registry/pytorch-mnist:v1
```

## Interview talking points
- Why env vars over CLI args for containers?
- Why pin the base image tag (e.g., `cuda12.1-cudnn8-runtime` not `latest`)?
- What's the difference between `CMD` and `ENTRYPOINT`?
