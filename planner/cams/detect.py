"""Detect vehicles on the recorded Hua Chiew frames (perception's D-FINE-X VisDrone detector, GPU).

    python -m cams.detect [--day 2026-10-19 --from 09:00 --minutes 30]

Writes data/det/<day>_<from>/<cam>.parquet: one row per box (ts, sec after --from, cls, score, x1, y1, x2, y2), plus
frames.parquet (cam, ts, sec) for every frame read, so frames without boxes are known too. Frames and boxes stay
under data/ (PDPA).
"""
import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cams.geo import CAMS, ROOT

PERCEPTION = ROOT.parent / "perception"
sys.path.insert(0, str(PERCEPTION))
from perception.detect import Detector  # noqa: E402

BATCH = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-10-19")
    ap.add_argument("--from", dest="start", default="09:00")
    ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--thresh", type=float, default=0.3)  # serve.py's default
    args = ap.parse_args()

    t0 = datetime.fromisoformat(f"{args.day}T{args.start}:00+07:00")
    t1 = t0 + timedelta(minutes=args.minutes)
    out = ROOT / "data/det" / f"{args.day}_{args.start.replace(':', '')}"
    out.mkdir(parents=True, exist_ok=True)
    det = Detector(str(PERCEPTION / "data/models/dfine_x_visdrone"))
    frames = []
    for cam in CAMS:
        tab = pq.read_table(PERCEPTION / f"data/raw/{cam}/{args.day}.parquet", columns=["ts", "jpeg"],
                            filters=[("ts", ">=", t0.isoformat()[:19]), ("ts", "<", t1.isoformat()[:19])])
        ts, jpgs = tab.column("ts").to_pylist(), tab.column("jpeg").to_pylist()
        rows = []
        for i in range(0, len(ts), BATCH):
            imgs = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in jpgs[i:i + BATCH]]
            for t, boxes in zip(ts[i:i + BATCH], det(imgs, thresh=args.thresh)):
                sec = (datetime.fromisoformat(t) - t0).total_seconds()
                frames.append((cam, t, sec))
                rows += [(t, sec, *b) for b in boxes]
        df = pd.DataFrame(rows, columns=["ts", "sec", "cls", "score", "x1", "y1", "x2", "y2"])
        df.to_parquet(out / f"{cam}.parquet", index=False)
        print(f"{cam}: {len(ts)} frames, {len(df)} boxes ({df.cls.value_counts().to_dict()})", flush=True)
    pd.DataFrame(frames, columns=["cam", "ts", "sec"]).to_parquet(out / "frames.parquet", index=False)


if __name__ == "__main__":
    main()
