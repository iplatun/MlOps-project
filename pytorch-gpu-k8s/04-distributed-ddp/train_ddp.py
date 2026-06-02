"""
PyTorch DistributedDataParallel (DDP) training.

Launch locally (2 GPUs):
    torchrun --nproc_per_node=2 train_ddp.py

Inside a Kubernetes Job, torchrun reads MASTER_ADDR / MASTER_PORT /
WORLD_SIZE / RANK from environment variables set by the Job spec.
"""

import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms


class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def setup():
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def cleanup():
    dist.destroy_process_group()


def main():
    setup()
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        print(f"DDP training: world_size={world_size}")

    epochs = int(os.getenv("EPOCHS", "5"))
    batch_size = int(os.getenv("BATCH_SIZE", "128"))
    lr = float(os.getenv("LR", "1e-3")) * world_size  # linear LR scaling rule

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.MNIST("/data", train=True, download=(rank == 0), transform=transform)
    val_ds = datasets.MNIST("/data", train=False, download=False, transform=transform)

    # DistributedSampler ensures each rank sees a non-overlapping data shard
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=train_sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=4, pin_memory=True)

    model = ConvNet().to(device)
    model = DDP(model, device_ids=[local_rank])
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)  # ensures different shuffling per epoch
        model.train()
        t0 = time.time()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            criterion(model(images), labels).backward()
            optimizer.step()

        # Only rank 0 evaluates and logs
        if rank == 0:
            model.eval()
            correct = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    correct += model(images).argmax(1).eq(labels).sum().item()
            acc = correct / len(val_ds)
            print(f"Epoch {epoch}/{epochs} | val_acc={acc:.4f} | time={time.time()-t0:.1f}s")

    if rank == 0:
        model_dir = os.getenv("MODEL_DIR", "/model")
        os.makedirs(model_dir, exist_ok=True)
        # Save the underlying module, not the DDP wrapper
        torch.save(model.module.state_dict(), f"{model_dir}/model.pt")
        print(f"Model saved to {model_dir}/model.pt")

    cleanup()


if __name__ == "__main__":
    main()
