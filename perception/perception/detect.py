"""Pretrained COCO vehicle detectors through transformers, FP16 on the GPU."""
import torch
from torchvision.ops import nms
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODELS = {
    "rtdetr_v2_r18": "PekingU/rtdetr_v2_r18vd",
    "dfine_s": "ustc-community/dfine-small-coco",
    "dfine_m": "ustc-community/dfine-medium-coco",
    "dfine_x": "ustc-community/dfine-xlarge-obj2coco",
    "dfine_m_vd": "data/models/dfine_m_visdrone",  # fine-tuned on VisDrone; these weights are not published
    "dfine_x_vd": "data/models/dfine_x_visdrone",  # same, D-FINE-X obj2coco; not published (results: docs/RESULTS.md at the repo root)
}
KEEP = {"car": "car", "motorbike": "motorcycle", "bus": "bus", "truck": "truck"}  # model label -> our class
NMS_IOU = 0.6  # D-FINE has no NMS; on 1654 it boxed ~1 in 6 vehicles twice (eval 2026-11-02, docs/design.md)
INSIDE = 0.8  # a box this much inside a better one is a part of the same vehicle (2026-11-02; gate unchanged)


def dedupe(dets, iou=NMS_IOU, inside=INSIDE):
    """Class-agnostic NMS over [(cls, score, x1, y1, x2, y2), ...]: of boxes overlapping by IoU > iou, the best scoring
    stays, so a vehicle boxed as both car and truck counts once. Then a box whose area lies more than `inside` within a
    better-scoring kept box goes too (a small box on part of a vehicle, which IoU misses)."""
    if not dets:
        return dets
    keep = nms(torch.tensor([d[2:] for d in dets], dtype=torch.float32), torch.tensor([d[1] for d in dets]), iou).tolist()
    kept = []
    for i in keep:  # best score first
        x1, y1, x2, y2 = dets[i][2:]
        area = max((x2 - x1) * (y2 - y1), 1e-6)
        if all(max(0, min(x2, b[4]) - max(x1, b[2])) * max(0, min(y2, b[5]) - max(y1, b[3])) / area <= inside
               for b in (dets[j] for j in kept)):
            kept.append(i)
    return [dets[i] for i in sorted(kept)]


class Detector:
    def __init__(self, name):
        path = MODELS.get(name, name)  # a MODELS key or a local checkpoint dir
        self.proc = AutoImageProcessor.from_pretrained(path)
        self.model = AutoModelForObjectDetection.from_pretrained(path, dtype=torch.float16).cuda().eval()
        self.labels = self.model.config.id2label

    @torch.no_grad()
    def __call__(self, imgs_bgr, thresh=0.2):
        """[(cls, score, x1, y1, x2, y2), ...] per BGR image; every vehicle box scoring >= thresh, after dedupe."""
        inputs = self.proc(images=[im[:, :, ::-1].copy() for im in imgs_bgr], return_tensors="pt").to("cuda", torch.float16)
        out = self.model(**inputs)
        res = self.proc.post_process_object_detection(out, threshold=thresh, target_sizes=[im.shape[:2] for im in imgs_bgr])
        return [dedupe([(KEEP[self.labels[l]], round(s, 3), *[round(v, 1) for v in b])
                        for s, l, b in zip(r["scores"].tolist(), r["labels"].tolist(), r["boxes"].tolist())
                        if self.labels[l] in KEEP]) for r in res]
