"""Vehicle counts at a line from per-frame boxes (E4: real counts for the GEH check against SUMO).

A plain IoU tracker links boxes frame to frame (no appearance model, no track ids leave this module), and a vehicle is
counted when the bottom centre of its box crosses the line segment. Without tracks, a zone's occupancy undercounts the
motorcycle swarms that pass side by side.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    """IoU matrix of boxes a (n, 4) and b (m, 4), x1 y1 x2 y2."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def track(df, min_iou=0.1, max_gap=3):
    """df (frame, t, cls, score, x1, y1, x2, y2) with a `track` column added. Boxes match the live tracks' last boxes by
    IoU (optimal assignment, >= min_iou); a track not seen for more than max_gap kept frames ends."""
    df = df.sort_values("frame", kind="stable").reset_index(drop=True)
    df["track"] = -1
    live = {}  # track -> (frame ordinal last seen, box)
    nxt = 0
    for n, (_, g) in enumerate(df.groupby("frame", sort=True)):
        live = {k: v for k, v in live.items() if n - v[0] <= max_gap + 1}
        boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        keys = list(live)
        matched = {}
        if keys:
            m = iou(boxes, np.array([live[k][1] for k in keys]))
            for r, c in zip(*linear_sum_assignment(-m)):
                if m[r, c] >= min_iou:
                    matched[r] = keys[c]
        for r, idx in enumerate(g.index):
            k = matched.get(r)
            if k is None:
                k, nxt = nxt, nxt + 1
            df.at[idx, "track"] = k
            live[k] = (n, boxes[r])
    return df


def _side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def crossings(tracked, line):
    """[(track, t, cls, direction)] of the tracks whose box bottom centre crosses the segment line = ((x, y), (x, y));
    direction +1 when it ends on the side where (b - a) x (p - a) > 0 (on screen, y down: right of a -> b), else -1.
    A track counts once: at its first crossing. cls is the track's most frequent class."""
    a, b = np.array(line[0], float), np.array(line[1], float)
    out = []
    for k, g in tracked.groupby("track"):
        pts = np.c_[(g.x1 + g.x2) / 2, g.y2]
        s = [_side(a, b, p) for p in pts]
        last = None  # index of the last point off the line
        for i in range(len(pts)):
            if s[i] == 0:
                continue  # on the line: decided by the next point off it
            if last is not None and s[last] * s[i] < 0 and _side(pts[last], pts[i], a) * _side(pts[last], pts[i], b) < 0:
                out.append((k, g.t.iloc[i], g.cls.mode().iloc[0], 1 if s[i] > 0 else -1))
                break
            last = i
    return out


def counts(cross, bin_s=900):
    """DataFrame of counts per time bin (start, Bangkok time), direction and class from crossings()."""
    df = pd.DataFrame(cross, columns=["track", "t", "cls", "direction"])
    df["bin"] = pd.to_datetime(df.t).dt.floor(f"{bin_s}s")
    return df.groupby(["bin", "direction", "cls"]).size().rename("n").reset_index()
