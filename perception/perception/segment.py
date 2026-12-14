"""Instance masks for detected vehicles: SAM 2.1 prompted with each detector box (fp16, GPU)."""
import numpy as np

MODELS = {
    "sam2.1_large": "facebook/sam2.1-hiera-large",
    "sam2.1_base": "facebook/sam2.1-hiera-base-plus",
}
CHUNK = 64  # boxes per mask-decoder call; bounds the upscaled-mask memory
MASK_IOU = 0.5  # two masks overlapping this much (of their union) are one vehicle
MASK_INSIDE = 0.8  # a mask this much inside a better one is a part of the same vehicle


def mask_box(mask):
    """Tight (x1, y1, x2, y2) of a bool HxW mask, x2/y2 exclusive; None if empty. y2 is the lowest mask pixel + 1, the
    vehicle's ground contact."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def mask_dedupe(dets, masks, iou=MASK_IOU, inside=MASK_INSIDE):
    """Class-agnostic dedupe of [(cls, score, ...), ...] with one bool mask each, on the masks: of detections whose
    masks overlap by IoU > iou, or one mask lies more than `inside` within a better-scoring kept one, only the best
    stays. Returns (dets, masks) of the kept, in input order."""
    kept = []
    for i in sorted(range(len(dets)), key=lambda i: -dets[i][1]):
        area = int(masks[i].sum())
        ok = True
        for j in kept:
            inter = int(np.logical_and(masks[i], masks[j]).sum())
            if inter and (inter / (area + int(masks[j].sum()) - inter) > iou or inter / area > inside):
                ok = False
                break
        if ok:
            kept.append(i)
    kept.sort()
    return [dets[i] for i in kept], [masks[i] for i in kept]


class Segmenter:
    def __init__(self, name="sam2.1_large"):
        import torch
        from transformers import Sam2Model, Sam2Processor
        path = MODELS.get(name, name)
        self.proc = Sam2Processor.from_pretrained(path)
        self.model = Sam2Model.from_pretrained(path, dtype=torch.float16).cuda().eval()

    def masks(self, img_bgr, boxes):
        """One bool HxW mask per [x1, y1, x2, y2] box prompt (multimask_output=False); the image is encoded once."""
        import torch
        if not len(boxes):
            return []
        h, w = img_bgr.shape[:2]
        out = []
        with torch.no_grad():
            inp = self.proc(images=img_bgr[:, :, ::-1].copy(), return_tensors="pt").to("cuda", torch.float16)
            emb = self.model.get_image_embeddings(inp["pixel_values"])
            for i in range(0, len(boxes), CHUNK):
                bx = self.proc(images=None, original_sizes=inp["original_sizes"], input_boxes=[[list(map(float, b)) for b in boxes[i:i + CHUNK]]],
                               return_tensors="pt")["input_boxes"].to("cuda", torch.float16)
                pred = self.model(image_embeddings=emb, input_boxes=bx, multimask_output=False).pred_masks
                m = self.proc.post_process_masks(pred, inp["original_sizes"])[0]  # (n, 1, H, W) bool
                out += list(m[:, 0].cpu().numpy())
        return out
