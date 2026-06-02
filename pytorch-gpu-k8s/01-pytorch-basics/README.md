# 01 — PyTorch Basics: CNN on MNIST

**Goal:** Get comfortable with the PyTorch training loop, GPU device handling, and checkpointing.

## What you'll learn
- `nn.Module`, `nn.Sequential`, `forward()`
- Training loop: `loss.backward()` → `optimizer.step()`
- Moving tensors to GPU with `.to(device)`
- Saving and loading model checkpoints

## Run

```bash
pip install -r requirements.txt

# CPU
python train_mnist.py

# GPU (if available — PyTorch auto-detects)
python train_mnist.py --epochs 10 --batch-size 256
```

## Key concepts to study

| Concept | Where in code |
|---|---|
| Model definition | `ConvNet` class |
| Device-agnostic code | `device = torch.device("cuda" if ...)` |
| Training loop | `train_epoch()` |
| Checkpointing | `torch.save(model.state_dict(), ...)` |
| LR scheduling | `StepLR` in `main()` |

## Interview talking points
- Why `optimizer.zero_grad()` before `backward()`?
- What does `model.eval()` change vs `model.train()`?
- How does `torch.no_grad()` reduce memory during evaluation?
