"""SAM 3 text-prompted vehicles (car/motorcycle/bus/truck) over the labeling sample, and the union with D-FINE.

    python scripts/sam3_frames.py                      # run SAM 3: data/det/sam3/1654.parquet, masks in data/seg/sam3/
    python scripts/sam3_frames.py --union-only         # data/det/union_sam3: D-FINE boxes + SAM 3 boxes D-FINE lacks
Same columns as detect_frames.py (image, ts, cls, score, x1, y1, x2, y2), so eval_queue.py --det sam3 reads it.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.sam3 import MIN_SCORE, frame, rows_of, union  # noqa: E402


def run(args, frames, cam):
    import torch
    from perception.sam3 import Sam3
    seg_dir = Path("data/seg") / args.name
    seg_dir.mkdir(parents=True, exist_ok=True)
    model = Sam3()
    torch.cuda.reset_peak_memory_stats()
    gpu = torch.cuda.get_device_name()
    rows, lat = [], []
    for fr in frames.itertuples():
        img = cv2.imread(str(args.labels / "frames" / fr.image))
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = model([img], args.min_score)[0]
        torch.cuda.synchronize()
        lat.append((time.perf_counter() - t) * 1000)
        rows += rows_of(fr.image, fr.ts, [d[:6] for d in out])
        if out:
            np.savez_compressed(seg_dir / (fr.image + ".npz"), bits=np.packbits(np.stack([d[6] for d in out]), axis=-1),
                                w=img.shape[1], cls=np.array([d[0] for d in out], "U10"),
                                score=np.array([d[1] for d in out], np.float32), boxes=np.array([d[2:6] for d in out], np.float32))
    lat = lat[1:]  # the first call warms up CUDA
    print(f"SAM 3 on {gpu}, batch 1: {np.percentile(lat, 50):.0f} ms/frame p50, {np.percentile(lat, 90):.0f} ms p90 "
          f"({len(rows) / len(frames):.0f} instances/frame), peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    return frame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="sam3")
    ap.add_argument("--labels", type=Path, default=Path("data/labels/1654"))
    ap.add_argument("--min-score", type=float, default=MIN_SCORE)
    ap.add_argument("--union-only", action="store_true", help="skip SAM 3; write union_<name> from the saved data/det/<name>")
    ap.add_argument("--base", default="dfine_x_vd_nms", help="detector for the union")
    ap.add_argument("--iou", type=float, default=0.5, help="union: add a SAM 3 box only below this IoU with every base box")
    args = ap.parse_args()

    cam = args.labels.name
    frames = pd.read_csv(args.labels / "frames.csv")
    det_dir = Path("data/det")
    if args.union_only:
        df = pd.read_parquet(det_dir / args.name / f"{cam}.parquet")
    else:
        df = run(args, frames, cam)
        (det_dir / args.name).mkdir(parents=True, exist_ok=True)
        df.to_parquet(det_dir / args.name / f"{cam}.parquet", index=False)
        print(f"{df.image.nunique()} frames, {len(df)} boxes ({df.cls.value_counts().to_dict()}) -> data/det/{args.name}/{cam}.parquet")
    base = pd.read_parquet(det_dir / args.base / f"{cam}.parquet")
    b, s = ({k: [r[2:] for r in g[["image", "ts", "cls", "score", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None)]
             for k, g in d.groupby("image")} for d in (base, df))
    ts = frames.set_index("image").ts
    rows = []
    for im in frames.image:
        rows += rows_of(im, ts[im], union(b.get(im, []), s.get(im, []), args.iou))
    out = det_dir / f"union_{args.name}" / f"{cam}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    u = frame(rows)
    u.to_parquet(out, index=False)
    print(f"union: {len(base)} {args.base} + {len(u) - len(base)} added -> {len(u)} boxes -> {out}")


if __name__ == "__main__":
    main()
