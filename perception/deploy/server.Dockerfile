# Live perception service (scripts/serve.py) for the RETINA hub's docker compose. Build from this repo's root:
#   docker build -f deploy/server.Dockerfile -t perception .
# Model weights aren't baked in: mount the Hugging Face cache at /root/.cache/huggingface (and data/models for
# local checkpoints). x86 + NVIDIA only; the GPU comes from the NVIDIA Container Toolkit (CDI).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir transformers opencv-python-headless pydantic numpy pandas pyarrow pyyaml requests av
WORKDIR /app
COPY perception perception
COPY scripts/serve.py scripts/serve.py
COPY lanes lanes
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "scripts/serve.py"]
