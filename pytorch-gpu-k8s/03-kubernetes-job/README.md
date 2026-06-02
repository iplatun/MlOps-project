# 03 — Kubernetes Jobs for Training

**Goal:** Run a containerised training job on Kubernetes, first on CPU then on a GPU node.

## Files

| File | Purpose |
|---|---|
| `training-job-cpu.yaml` | Single-pod CPU training Job |
| `training-job-gpu.yaml` | Single-GPU training Job with node selector |
| `pvc.yaml` | PersistentVolumeClaims for model and dataset storage |

## Prerequisites

- A running K8s cluster (minikube, kind, GKE, EKS, AKS…)
- NVIDIA device plugin installed for GPU jobs:
  ```bash
  kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.14.5/nvidia-device-plugin.yml
  ```
- Your image pushed to a registry accessible by the cluster

## Deploy

```bash
# Create storage
kubectl apply -f pvc.yaml

# CPU job
kubectl apply -f training-job-cpu.yaml
kubectl logs -f job/pytorch-mnist-cpu

# GPU job
kubectl apply -f training-job-gpu.yaml
kubectl logs -f job/pytorch-mnist-gpu
```

## Key K8s concepts

| Concept | Where |
|---|---|
| `nvidia.com/gpu` resource | `resources.limits` in GPU Job |
| Node affinity via `nodeSelector` | `accelerator: nvidia-gpu` |
| GPU taint toleration | `tolerations` block |
| `backoffLimit` | retries on pod failure |
| PVC for persistence | model survives pod deletion |

## Interview talking points
- Why must GPU `requests` == `limits`?
- What happens if the node selector finds no matching node?
- How would you expose training metrics from a Job pod?
