FROM pytorch/pytorch:2.6.0-cuda12.6-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt .

# Freeze pre-installed PyTorch/CUDA packages so pip cannot overwrite or upgrade them
RUN pip install --no-cache-dir --upgrade pip && \
    pip list --format=freeze | grep -E "^(torch|torchvision|torchaudio)==" > /tmp/constraints.txt && \
    pip install --no-cache-dir -c /tmp/constraints.txt -r requirements.txt
