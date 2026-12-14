# reflex: same code on x86 and Jetson, only the base image differs.
#   x86 laptop (default): PyTorch for CUDA 13.0; needs NVIDIA driver >= 580 and covers Blackwell (RTX 50xx).
#   Jetson (JetPack 6, L4T r36): --build-arg BASE=dustynv/l4t-pytorch:r36.4.0   (see README)
ARG BASE=pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime
FROM ${BASE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HOME=/tmp \
    HF_HOME=/models/hf \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    YOLO_OFFLINE=true \
    HF_HUB_OFFLINE=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 tzdata \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# Fail early if the base image has no torch; pip must never replace the base image's CUDA/L4T build.
RUN python3 -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
 && pip install -r requirements.txt \
 && python3 -c "import torch; print('torch still', torch.__version__)"

COPY reflex/ reflex/
CMD ["python3", "-m", "reflex.main"]
