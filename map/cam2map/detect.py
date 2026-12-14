"""Pretrained RT-DETRv2 vehicle detector (COCO). Detection accuracy is out of scope for this repo."""
import torch
from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

CKPT = "PekingU/rtdetr_v2_r18vd"
KEEP = {"car", "motorcycle", "bus", "truck"}

_proc = _model = None


def detect(img_bgr, thresh=0.4):
    """Return [(cls, score, x1, y1, x2, y2), ...] for vehicles in a BGR image."""
    global _proc, _model
    if _model is None:
        _proc = RTDetrImageProcessor.from_pretrained(CKPT)
        _model = RTDetrV2ForObjectDetection.from_pretrained(CKPT, torch_dtype=torch.float16).cuda().eval()
    h, w = img_bgr.shape[:2]
    inputs = _proc(images=img_bgr[:, :, ::-1].copy(), return_tensors="pt").to("cuda", torch.float16)
    with torch.no_grad():
        out = _model(**inputs)
    res = _proc.post_process_object_detection(out, threshold=thresh, target_sizes=[(h, w)])[0]
    dets = []
    for s, l, b in zip(res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()):
        cls = _model.config.id2label[l]
        if cls in KEEP:
            dets.append((cls, round(s, 3), *[round(v, 1) for v in b]))
    return dets
