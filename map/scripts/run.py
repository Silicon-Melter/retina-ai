"""Detect vehicles in camera frames and put their ground points (box bottom-centre) on the map."""
import argparse
import colorsys
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cam2map import geo  # noqa: E402
from cam2map.detect import detect  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cam", required=True)
ap.add_argument("--frames", nargs="+", required=True, help="jpg files and/or directories")
ap.add_argument("--out", default="data/out")
a = ap.parse_args()

cal = yaml.safe_load(open(f"calib/{a.cam}.yaml"))
origin = cal["origin"]
H = geo.fit(cal["points"], origin)
meta = json.load(open(f"data/sat/{a.cam}.json"))
sat = cv2.imread(f"data/sat/{a.cam}.png")
out = Path(a.out) / a.cam
out.mkdir(parents=True, exist_ok=True)

files = []
for f in map(Path, a.frames):
    files += sorted(f.glob("*.jpg")) if f.is_dir() else [f]

# Satellite crop = camera footprint (frame border mapped to the ground) plus a margin.
W, Hh = cal["frame"]
border = [(u, 0) for u in range(0, W + 1, 8)] + [(W, v) for v in range(0, Hh + 1, 8)] + \
         [(u, Hh) for u in range(W, -1, -8)] + [(0, v) for v in range(Hh, -1, -8)]
bx, by = geo.latlon_to_sat(meta, *geo.image_to_latlon(H, origin, *np.array(border, float).T))
x0, y0 = max(int(bx.min()) - 20, 0), max(int(by.min()) - 20, 0)
x1, y1 = min(int(bx.max()) + 20, sat.shape[1]), min(int(by.max()) + 20, sat.shape[0])
S = 2.5  # camera frame upscale
k = Hh * S / (y1 - y0)  # satellite crop scale so both halves have the same height
cw, ch = int((x1 - x0) * k), int((y1 - y0) * k)


def to_right(sx, sy):
    """Satellite pixel -> right-half pixel. The crop is rotated 180 deg (south up) to match the camera, which looks SSW."""
    return np.int32(cw - 1 - (np.asarray(sx) - x0) * k), np.int32(ch - 1 - (np.asarray(sy) - y0) * k)


ts_cache = {}


def ts_of(f):
    idx = f.parent / "index.csv"
    if idx not in ts_cache:
        ts_cache[idx] = {r["file"]: r["ts"] for r in csv.DictReader(open(idx))} if idx.exists() else {}
    return ts_cache[idx].get(f.name)


def color(i):
    r, g, b = colorsys.hsv_to_rgb((i * 0.618) % 1, 0.9, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


for f in files:
    img = cv2.imread(str(f))
    dets = detect(img)
    ts = ts_of(f)
    feats = []
    left = cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    right = cv2.rotate(cv2.resize(sat[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_CUBIC), cv2.ROTATE_180)
    cv2.polylines(right, [np.stack(to_right(bx, by), 1)], True, (255, 255, 255), 1, cv2.LINE_AA)
    n_out = 0
    for i, (cls, score, ax1, ay1, ax2, ay2) in enumerate(dets, 1):
        u, v = (ax1 + ax2) / 2, ay2  # ground point = box bottom-centre (near the bumper, not the vehicle centre)
        lat, lon = geo.image_to_latlon(H, origin, u, v)
        sx, sy = geo.latlon_to_sat(meta, lat, lon)
        inside = 0 <= sx < sat.shape[1] and 0 <= sy < sat.shape[0]
        n_out += not inside
        props = {"id": i, "cls": cls, "score": score, "bbox": [ax1, ay1, ax2, ay2], "outside_sat": not inside}
        if ts:
            props["ts"] = ts
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "Point", "coordinates": [round(float(lon), 7), round(float(lat), 7)]}})
        c = color(i)
        cv2.rectangle(left, (int(ax1 * S), int(ay1 * S)), (int(ax2 * S), int(ay2 * S)), c, 2)
        cv2.circle(left, (int(u * S), int(v * S)), 4, c, -1)
        cv2.putText(left, str(i), (int(ax1 * S), int(ay1 * S) - 4), 0, 0.6, c, 2, cv2.LINE_AA)
        if inside:
            p = tuple(int(c) for c in to_right(sx, sy))
            cv2.circle(right, p, 6, c, -1)
            cv2.circle(right, p, 6, (0, 0, 0), 1)
            cv2.putText(right, str(i), (p[0] + 7, p[1] + 5), 0, 0.5, c, 2, cv2.LINE_AA)
    cv2.putText(left, f"{a.cam} {ts or f.stem}", (8, 22), 0, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(right, "Imagery (c) Esri", (6, ch - 8), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.arrowedLine(right, (cw - 25, 20), (cw - 25, 55), (255, 255, 255), 2, tipLength=0.3)
    cv2.putText(right, "N", (cw - 31, 75), 0, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / f"{f.stem}.png"), np.hstack([left, right]))
    json.dump({"type": "FeatureCollection", "features": feats}, open(out / f"{f.stem}.geojson", "w"))
    print(f"{f.name}: {len(dets)} vehicles" + (f", {n_out} outside satellite image" if n_out else ""))
