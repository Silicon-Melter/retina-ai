"""Sample frames to label from a camera's packed days, stratified by condition and spread over the days.

Conditions by Bangkok time: am_peak 07-09, pm_peak 16-19, night 22-06, offpeak the rest. Rain isn't known
from the clock, so annotators tag it per frame. Picked frames are at least --min-gap seconds apart. Writes the
original JPEG bytes as <out>/frames/<day>_<file> and <out>/frames.csv (image, day, ts, condition, dx, dy, double,
box): only frames inside the lane file's span that match its reference view are kept, (dx, dy) is the frame's view
offset (perception/view.py), double marks the frames a second annotator also labels, box the ones that also get
bounding boxes.

    python scripts/sample_frames.py --cam 1654 --n 500 --out data/labels/1654
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.frames import RAW, index  # noqa: E402
from perception.lanes import load  # noqa: E402
from perception.view import View  # noqa: E402

CONDITIONS = ["am_peak", "pm_peak", "offpeak", "night"]


def condition(hour):
    if 7 <= hour < 9:
        return "am_peak"
    if 16 <= hour < 19:
        return "pm_peak"
    if hour >= 22 or hour < 6:
        return "night"
    return "offpeak"


def pick(cands, n, min_gap, rng):
    """About n rows from cands, each day's share in proportion to its frames, no two within min_gap seconds."""
    taken = []
    for _, g in cands.groupby("day"):
        times = []
        for _, row in g.iloc[rng.permutation(len(g))].iterrows():
            if len(times) == round(n * len(g) / len(cands)):
                break
            if all(abs((row.t - t).total_seconds()) >= min_gap for t in times):
                taken.append(row)
                times.append(row.t)
    return pd.DataFrame(taken)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="1654")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--double", type=float, default=0.1, help="share of frames a second annotator labels")
    ap.add_argument("--box", type=int, default=200, help="frames that also get bounding boxes")
    ap.add_argument("--min-gap", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = load(args.cam)
    view = View.from_cfg(cfg)
    idx = index(args.cam)
    idx["t"] = pd.to_datetime(idx.ts.str[:23])  # Bangkok wall-clock time
    idx = idx[(idx.t >= cfg["span"][0]) & (idx.t < cfg["span"][1])]
    idx["condition"] = idx.t.dt.hour.map(condition)
    per = args.n // len(CONDITIONS)
    s = pd.concat([pick(idx[idx.condition == c], int(per * 1.15), args.min_gap, rng) for c in CONDITIONS],
                  ignore_index=True)  # 15% spare for frames that fail the view check

    jpeg = {}
    for day, g in s.groupby("day"):
        t = pq.read_table(RAW / str(args.cam) / f"{day}.parquet", columns=["file", "jpeg"],
                          filters=[("file", "in", g.file.tolist())])
        jpeg.update({(day, f): b for f, b in zip(t["file"].to_pylist(), t["jpeg"].to_pylist())})
    offs = [view.offset(cv2.imdecode(np.frombuffer(jpeg[(d, f)], np.uint8), cv2.IMREAD_COLOR)) for d, f in zip(s.day, s.file)]
    s["dx"] = [o[0] if o else np.nan for o in offs]
    s["dy"] = [o[1] if o else np.nan for o in offs]
    print(f"{s.dx.isna().sum()} of {len(s)} picked frames failed the view check")
    s = s.dropna(subset=["dx"])
    s = pd.concat([g.iloc[rng.permutation(len(g))[:per]] for _, g in s.groupby("condition")], ignore_index=True)
    s["image"] = s.day + "_" + s.file
    s["double"] = 0
    s.loc[rng.choice(len(s), int(len(s) * args.double), replace=False), "double"] = 1
    s["box"] = 0
    for c in CONDITIONS:  # box frames spread evenly over conditions
        rows = s.index[s.condition == c]
        s.loc[rng.choice(rows, args.box // len(CONDITIONS), replace=False), "box"] = 1

    (args.out / "frames").mkdir(parents=True, exist_ok=True)
    for day, f in zip(s.day, s.file):
        (args.out / "frames" / f"{day}_{f}").write_bytes(jpeg[(day, f)])
    s[["dx", "dy"]] = s[["dx", "dy"]].round(2)
    s = s.sort_values("ts")[["image", "day", "ts", "condition", "dx", "dy", "double", "box"]]
    s.to_csv(args.out / "frames.csv", index=False)
    print(s.groupby(["condition", "day"]).size().unstack(fill_value=0))
    print(f"{len(s)} frames, {s.double.sum()} double, {s.box.sum()} box -> {args.out}")


if __name__ == "__main__":
    main()
