FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY train.py .

ENV EPOCHS=5 \
    BATCH_SIZE=128 \
    LR=0.001 \
    MODEL_DIR=/model

VOLUME ["/data", "/model"]

CMD ["python", "train.py"]
