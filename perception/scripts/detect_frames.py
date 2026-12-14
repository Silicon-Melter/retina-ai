"""Run a detector over the labeling sample; keep every vehicle box with score >= 0.2 (masks apply later, in reference
coordinates: perception/queue.py frame_states).

    python scripts/detect_frames.py --model rtdetr_v2_r18 --labels data/labels/1654 --out data/det
Writes <out>/<model>/<cam>.parquet: image, ts, cls, score, x1, y1, x2, y2.
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.detect import MODELS, Detector  # noqa: E402
from perception.lanes import lane_mask, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=f"one of {list(MODELS)} or a local checkpoint dir")
    ap.add_argument("--labels", type=Path, default=Path("data/labels/1654"))
    ap.add_argument("--out", type=Path, default=Path("data/det"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lane-mask", action="store_true", help="grey out everything outside the lanes before detecting")
    ap.add_argument("--days", nargs="+", help="only frames of these days")
    ap.add_argument("--name", help="output folder name under --out (default: the model)")
    args = ap.parse_args()
    if args.model not in MODELS and not os.path.isdir(args.model):
        ap.error(f"--model must be one of {list(MODELS)} or a checkpoint dir")

    cam = args.labels.name
    frames = pd.read_csv(args.labels / "frames.csv")
    if args.days:
        frames = frames[frames.day.isin(args.days)].reset_index(drop=True)
    cfg = load(cam) if args.lane_mask else None
    det = Detector(args.model)
    rows = []
    for i in range(0, len(frames), args.batch):
        part = frames.iloc[i:i + args.batch]
        imgs = [cv2.imread(str(args.labels / "frames" / f)) for f in part.image]
        if cfg:
            imgs = [lane_mask(im, cfg, (fr.dx, fr.dy)) for im, (_, fr) in zip(imgs, part.iterrows())]
        for (_, fr), dets in zip(part.iterrows(), det(imgs)):
            rows += [(fr.image, fr.ts, *d) for d in dets]
    out = args.out / (args.name or Path(args.model).name) / f"{cam}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["image", "ts", "cls", "score", "x1", "y1", "x2", "y2"])
    df.to_parquet(out, index=False)
    print(f"{len(frames)} frames, {len(df)} boxes ({df.cls.value_counts().to_dict()}) -> {out}")


if __name__ == "__main__":
    main()
