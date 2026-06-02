# 04 — Distributed Training with PyTorch DDP

**Goal:** Scale training across multiple GPUs using DistributedDataParallel (DDP) and run it as a Kubernetes Job.

## What you'll learn
- `torch.distributed` process group init with NCCL backend
- `DistributedSampler` — non-overlapping data shards per rank
- `DistributedDataParallel` wrapper and why you save `model.module`
- Linear LR scaling rule across ranks
- `torchrun` as the process launcher

## Run locally (2 GPUs)

```bash
pip install torchvision

torchrun --standalone --nproc_per_node=2 train_ddp.py
```

## Run on Kubernetes (4 GPUs, single node)

```bash
kubectl apply -f ../03-kubernetes-job/pvc.yaml   # if not already created
kubectl apply -f ddp-job-multi-gpu.yaml
kubectl logs -f job/pytorch-ddp-multi-gpu
```

## Key DDP concepts

| Concept | Code location |
|---|---|
| Process group init | `setup()` — `dist.init_process_group("nccl")` |
| Per-rank device | `cuda:{local_rank}` |
| Non-overlapping data | `DistributedSampler` in DataLoader |
| Gradient sync | Automatic inside `DDP` forward+backward |
| Only rank 0 logs/saves | `if rank == 0:` guards |
| Epoch-level shuffle | `train_sampler.set_epoch(epoch)` |

## Interview talking points
- What is the difference between DDP and model parallelism?
- Why NCCL instead of Gloo for GPU training?
- What does `set_epoch()` on the sampler do and why does it matter?
- How would you scale this to multi-node (multiple K8s pods)?
