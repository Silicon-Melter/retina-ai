#!/usr/bin/env bash
# Downloads the YOLO and CLIP weights into ./models (mounted at /models, never committed).
# Run once after the first build; reflex itself runs offline.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models logs spool
docker compose run --rm --no-deps -e YOLO_OFFLINE=false -e HF_HUB_OFFLINE=0 reflex python3 -c '
import os
from ultralytics import YOLO
from transformers import CLIPModel, CLIPProcessor
YOLO(os.path.join(os.environ["MODEL_DIR"], os.environ.get("YOLO_MODEL", "yolo11s.pt")))
m = os.environ.get("CLIP_MODEL", "openai/clip-vit-base-patch16")
CLIPModel.from_pretrained(m)
CLIPProcessor.from_pretrained(m)
print("models ready in", os.environ["MODEL_DIR"])
'
ls -la models
