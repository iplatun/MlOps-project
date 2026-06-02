FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

WORKDIR /app

RUN pip install --no-cache-dir torchvision>=0.17.0

COPY train_ddp.py .

ENV EPOCHS=5 \
    BATCH_SIZE=128 \
    MODEL_DIR=/model

VOLUME ["/data", "/model"]

# torchrun handles process spawning for DDP
ENTRYPOINT ["torchrun", "--standalone", "--nproc_per_node=gpu", "train_ddp.py"]
