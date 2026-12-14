"""Detection metrics for diagnosing misses (never the gate): AP at IoU 0.5 and recall."""
import numpy as np


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(preds, gts, thr=0.5):
    """preds: [(image, score, box)], gts: {image: [box]}. Returns per-pred TP flags (score order) and matched gts."""
    used = {k: [False] * len(v) for k, v in gts.items()}
    tp = []
    for img, _, box in sorted(preds, key=lambda p: -p[1]):
        cands = [(iou(box, g), j) for j, g in enumerate(gts.get(img, [])) if not used[img][j]]
        best = max(cands, default=(0, -1))
        if best[0] >= thr:
            used[img][best[1]] = True
        tp.append(best[0] >= thr)
    return np.array(tp, bool), used


def ap50(preds, gts):
    """VOC all-point AP of one class; nan when there are no ground-truth boxes."""
    n = sum(len(v) for v in gts.values())
    if n == 0:
        return float("nan")
    tp, _ = match(preds, gts)
    if len(tp) == 0:
        return 0.0
    rec = np.cumsum(tp) / n
    prec = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    r = np.r_[0, rec]
    return float(np.sum((r[1:] - r[:-1]) * prec))
