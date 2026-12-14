"""SAM 3 text-prompted instances ("car", "motorcycle", ...): finds vehicles itself, with masks (fp16, GPU)."""
import numpy as np
import pandas as pd

from perception.segment import mask_dedupe

MODEL = "facebook/sam3"
CLASSES = ["car", "motorcycle", "bus", "truck"]
MIN_SCORE = 0.2
MASK_IOU = 0.6  # same as detect.NMS_IOU
COLS = ["image", "ts", "cls", "score", "x1", "y1", "x2", "y2"]  # the det parquet schema (detect_frames.py)


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def box_inside(a, b):
    """Fraction of box a's area lying inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)


def union(base, extra, iou=0.5, inside=0.8):
    """base, extra: [(cls, score, x1, y1, x2, y2), ...]. base plus every extra box whose IoU with all base boxes is
    < iou and that is not more than `inside` within one of them. Extras are not deduped among themselves (the SAM 3
    list already is)."""
    out = list(base)
    for e in extra:
        if all(box_iou(e[2:], b[2:]) < iou and box_inside(e[2:], b[2:]) <= inside for b in base):
            out.append(e)
    return out


def rows_of(image, ts, dets):
    """[(cls, score, x1, y1, x2, y2), ...] of one frame -> parquet rows (image, ts, cls, score, x1, y1, x2, y2)."""
    return [(image, ts, c, round(float(s), 3), *[round(float(v), 1) for v in b]) for c, s, *b in dets]


def frame(rows):
    return pd.DataFrame(rows, columns=COLS)


class Sam3:
    def __init__(self, path=MODEL, classes=CLASSES):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.classes = list(classes)
        self.proc = Sam3Processor.from_pretrained(path)
        self.model = Sam3Model.from_pretrained(path, dtype=torch.float16).cuda().eval()
        tok = self.proc.tokenizer(self.classes, return_tensors="pt", padding="max_length", max_length=32)
        self.ids, self.att = tok["input_ids"].cuda(), tok["attention_mask"].cuda()

    def __call__(self, imgs_bgr, thresh=MIN_SCORE):
        """Per BGR image: [(cls, score, x1, y1, x2, y2, mask)], mask a bool HxW array; all prompts in one batch on a
        single image encode, then class-agnostic mask dedupe (IoU > MASK_IOU, or > 80% inside a better one)."""
        return [self.one(im, thresh) for im in imgs_bgr]

    def one(self, img_bgr, thresh):
        import torch
        n, (h, w) = len(self.classes), img_bgr.shape[:2]
        with torch.no_grad():
            pix = self.proc.image_processor(images=img_bgr[:, :, ::-1].copy(), return_tensors="pt")["pixel_values"]
            vis = self.model.vision_encoder(pix.to("cuda", torch.float16))
            vis.fpn_hidden_states = tuple(f.expand(n, *f.shape[1:]) for f in vis.fpn_hidden_states)
            vis.fpn_position_encoding = tuple(f.expand(n, *f.shape[1:]) for f in vis.fpn_position_encoding)
            out = self.model(vision_embeds=vis, input_ids=self.ids, attention_mask=self.att)
            res = self.proc.post_process_instance_segmentation(out, threshold=thresh, target_sizes=[(h, w)] * n)
        dets, masks = [], []
        for cls, r in zip(self.classes, res):
            for s, b, m in zip(r["scores"].tolist(), r["boxes"].tolist(), r["masks"].bool().cpu().numpy()):
                dets.append((cls, s, *b))
                masks.append(m)
        if not dets:
            return []
        dets, masks = mask_dedupe(dets, masks, MASK_IOU)
        return [(*d, m) for d, m in zip(dets, masks)]
