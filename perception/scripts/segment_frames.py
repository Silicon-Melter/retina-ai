"""Replace each detector box by the tight box of its SAM mask (optionally deduped on masks) over the labeling sample.

    python scripts/segment_frames.py --name sam21_box                     # V1: mask boxes, SAM run, masks saved
    python scripts/segment_frames.py --name sam21_box_dd --reuse sam21_box --dedupe   # V2: reuse the saved masks
Boxes come from --src (default data/det/dfine_x_vd_nms/<cam>.parquet). Writes data/det/<name>/<cam>.parquet with the
same columns (image, ts, cls, score, x1, y1, x2, y2) and data/seg/<name>/<image>.npz (packed masks + prompt boxes).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.segment import MASK_INSIDE, MASK_IOU, Segmenter, mask_box, mask_dedupe  # noqa: E402

COLS = ["image", "ts", "cls", "score", "x1", "y1", "x2", "y2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="output name under data/det and data/seg")
    ap.add_argument("--src", type=Path, default=Path("data/det/dfine_x_vd_nms/1654.parquet"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels/1654"))
    ap.add_argument("--model", default="sam2.1_large")
    ap.add_argument("--dedupe", action="store_true", help="drop duplicates on mask IoU / containment")
    ap.add_argument("--mask-iou", type=float, default=MASK_IOU)
    ap.add_argument("--inside", type=float, default=MASK_INSIDE)
    ap.add_argument("--reuse", help="take masks from data/seg/<this> instead of running SAM")
    ap.add_argument("--min-score", type=float, default=0.2)
    args = ap.parse_args()

    cam = args.labels.name
    frames = pd.read_csv(args.labels / "frames.csv")
    det = pd.read_parquet(args.src)
    det = det[det.score >= args.min_score]
    by = {k: g for k, g in det.groupby("image", sort=False)}
    seg_dir = Path("data/seg") / args.name
    seg_dir.mkdir(parents=True, exist_ok=True)
    seg = None if args.reuse else Segmenter(args.model)
    if seg:
        import torch
        torch.cuda.reset_peak_memory_stats()
        gpu = torch.cuda.get_device_name()
    lat, rows, n_in, n_empty = [], [], 0, 0
    for fr in frames.itertuples():
        g = by.get(fr.image)
        if g is None or not len(g):
            continue
        boxes = g[["x1", "y1", "x2", "y2"]].values
        if args.reuse:
            z = np.load(Path("data/seg") / args.reuse / (fr.image + ".npz"))
            masks = list(np.unpackbits(z["bits"], axis=-1)[..., :z["w"]].astype(bool))
        else:
            img = cv2.imread(str(args.labels / "frames" / fr.image))
            torch.cuda.synchronize()
            t = time.perf_counter()
            masks = seg.masks(img, boxes.tolist())
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t) * 1000)
            np.savez_compressed(seg_dir / (fr.image + ".npz"), bits=np.packbits(np.stack(masks), axis=-1), w=img.shape[1],
                                boxes=boxes.astype(np.float32), cls=g.cls.values.astype("U10"), score=g.score.values.astype(np.float32))
        dets = [(c, s, *b) for c, s, b in zip(g.cls, g.score, boxes.tolist())]
        n_in += len(dets)
        if args.dedupe:
            dets, masks = mask_dedupe(dets, masks, args.mask_iou, args.inside)
        for (c, s, *b), m in zip(dets, masks):
            mb = mask_box(m)
            n_empty += mb is None
            rows.append((fr.image, fr.ts, c, s, *[round(v, 1) for v in (mb or b)]))  # an empty mask keeps its prompt box
    out = Path("data/det") / args.name / f"{cam}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=COLS)
    df.to_parquet(out, index=False)
    print(f"{df.image.nunique()} frames, {n_in} prompt boxes -> {len(df)} boxes ({n_empty} empty masks kept as boxes) -> {out}")
    if lat:
        print(f"SAM {args.model} on {gpu}: {np.percentile(lat, 50):.0f} ms/frame p50, {np.percentile(lat, 90):.0f} ms p90 "
              f"({n_in / len(lat):.0f} boxes/frame mean), peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
