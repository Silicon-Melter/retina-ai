"""Score a candidate camera calibration against a reference one, e.g. a blind calibration against the human's.
The reference is the answer key: whoever calibrates blind never runs this.

    python -m cams.calib_eval --cam 1768 --cand A.yaml --ref B.yaml [--png data/x.png] [--floor 20]

- lane loss: SUMO lane samples every 1 m that are visible in the reference view (in frame, in front, v >= 72 and
  <= 100 m from the origin: sync's zone), projected with both calibrations: pixel error median / mean / P90,
  coverage (the share the candidate projects in front at all), and the median inside / outside the hull of the
  reference's points;
- ground loss at the detections of 09:00-09:30 (box bottom-centres) that the reference maps within 100 m: metres,
  median / P90 overall and by distance band, split into across-lane and along-lane parts against the nearest lane;
- same-lane agreement: of the detections the reference snaps to a lane (nearest lane sample within 3.5 m, as sync
  does), the share the candidate snaps to the same lane.
`--floor N` also scores N random split-half refits of the reference's points against the reference itself: how far
the reference's own points leave it uncertain (the noise floor).
"""
import argparse
import json
import random

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from cams import geo
from cams.calib_ui import DET_DIR, _meta, lanes_near
from cams.render import CYAN, MAGENTA, W, H, homography, label, lines, plate, project

V_MIN, RANGE_M, SNAP_M = 72, 100.0, 3.5
BANDS = [(0, 30), (30, 60), (60, 100)]


def lane_samples(cam, origin, step=1.0):
    """(N x 2 east/north metres, N lane ids, N x 2 unit tangents) every step metres along the lanes near the camera."""
    pts, ids, tans = [], [], []
    for ln in lanes_near(cam):
        e, n = geo.latlon_to_m(origin, *np.array(ln["latlon"]).T)
        xy = np.stack([e, n], axis=1)
        for a, b in zip(xy[:-1], xy[1:]):
            L = np.hypot(*(b - a))
            if L < 1e-6:
                continue
            k = max(1, int(L // step))
            t = (b - a) / L
            for i in range(k):
                pts.append(a + (b - a) * i / k)
                ids.append(ln["id"])
                tans.append(t)
    return np.array(pts), np.array(ids), np.array(tans)


def detections(cam):
    df = pd.read_parquet(DET_DIR / f"{cam}.parquet", columns=["x1", "x2", "y2"])
    return ((df.x1 + df.x2) / 2).to_numpy(), df.y2.to_numpy()


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median": round(float(np.median(x)), 2), "mean": round(float(x.mean()), 2),
            "p90": round(float(np.percentile(x, 90)), 2)}


def ground_errors(cam, cand, ref, lanes=None, dets=None):
    """Per detection the reference maps within RANGE_M: (distance from origin, error m, across m, along m,
    reference lane, candidate lane); lanes are '' where nothing is within SNAP_M."""
    origin = ref["origin"]
    pts, ids, tans = lanes if lanes is not None else lane_samples(cam, origin)
    u, v = dets if dets is not None else detections(cam)
    er, nr = project(homography(ref), u, v)
    dist = np.hypot(er, nr)
    keep = np.isfinite(er) & (dist <= RANGE_M)
    er, nr, dist, u, v = er[keep], nr[keep], dist[keep], u[keep], v[keep]
    ec, nc = project(homography(cand), u, v)
    tree = cKDTree(pts)
    dr, ir = tree.query(np.stack([er, nr], axis=1))
    t = tans[ir]
    d = np.stack([ec - er, nc - nr], axis=1)
    along = np.abs((d * t).sum(axis=1))
    across = np.abs(d[:, 0] * t[:, 1] - d[:, 1] * t[:, 0])
    ok = np.isfinite(ec)
    dc = np.full(len(ec), np.inf)
    ic = np.zeros(len(ec), int)
    if ok.any():
        dc[ok], ic[ok] = tree.query(np.stack([ec[ok], nc[ok]], axis=1))
    lane_r = np.where(dr <= SNAP_M, ids[ir], "")
    lane_c = np.where(dc <= SNAP_M, ids[ic], "")
    return dist, np.hypot(d[:, 0], d[:, 1]), across, along, lane_r, lane_c


def compare(cam, cand, ref, lanes=None, dets=None):
    origin = ref["origin"]
    lanes = lanes if lanes is not None else lane_samples(cam, origin)
    pts = lanes[0]
    ur, vr = project(np.linalg.inv(homography(ref)), pts[:, 0], pts[:, 1])
    vis = np.isfinite(ur) & (ur >= 0) & (ur < W) & (vr >= V_MIN) & (vr < H) & (np.hypot(*pts.T) <= RANGE_M)
    uc, vc = project(np.linalg.inv(homography(cand)), pts[vis, 0], pts[vis, 1])
    err = np.hypot(uc - ur[vis], vc - vr[vis])
    out = {"lane_px": stats(err), "lane_coverage": round(float(np.isfinite(err).mean()), 3) if len(err) else 0.0}
    if len(ref.get("points", [])) >= 3 and not ref.get("pose"):
        hull = cv2.convexHull(np.array([p["px"] for p in ref["points"]], np.float32))
        inside = np.array([cv2.pointPolygonTest(hull, (float(a), float(b)), False) >= 0
                           for a, b in zip(ur[vis], vr[vis])])
        out["lane_px_inside_hull"] = stats(err[inside]) if len(err) else {"n": 0}
        out["lane_px_outside_hull"] = stats(err[~inside]) if len(err) else {"n": 0}
    dist, e, across, along, lr, lc = ground_errors(cam, cand, ref, lanes, dets)
    out["ground_m"] = stats(e)
    out["ground_m_by_band"] = {f"{a}-{b} m": stats(e[(dist >= a) & (dist < b)]) for a, b in BANDS}
    out["across_lane_m"] = stats(across)
    out["along_lane_m"] = stats(along)
    snapped = lr != ""
    out["same_lane"] = round(float((lc[snapped] == lr[snapped]).mean()), 3) if snapped.any() else None
    out["detections_scored"] = int(len(e))
    return out


def floor(cam, ref, n=20, seed=0):
    """Median of each headline number over split-half refits of the reference's points, scored against the ref."""
    rng = random.Random(seed)
    lanes, dets = lane_samples(cam, ref["origin"]), detections(cam)
    rows = []
    for _ in range(n):
        pts = ref["points"][:]
        rng.shuffle(pts)
        for half in (pts[:len(pts) // 2], pts[len(pts) // 2:]):
            if len(half) >= 4:
                r = compare(cam, {"origin": ref["origin"], "points": half}, ref, lanes, dets)
                rows.append([r["lane_px"].get("median"), r["ground_m"].get("median"), r["ground_m"].get("p90"),
                             r["same_lane"]])
    a = np.array(rows, float)
    return {"refits": len(rows), "lane_px_median": round(float(np.nanmedian(a[:, 0])), 2),
            "ground_m_median": round(float(np.nanmedian(a[:, 1])), 2),
            "ground_m_p90": round(float(np.nanmedian(a[:, 2])), 2), "same_lane": round(float(np.nanmedian(a[:, 3])), 3)}


def overlay(cam, cand, ref, path):
    """The plate at 3x with the reference's lanes (cyan) and the candidate's (magenta)."""
    img = Image.fromarray(cv2.cvtColor(cv2.resize(plate(cam), (W * 3, H * 3), interpolation=cv2.INTER_CUBIC),
                                       cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for calib, color in ((ref, CYAN), (cand, MAGENTA)):
        Hi = np.linalg.inv(homography(calib))
        for ln in lanes_near(cam):
            e, n = geo.latlon_to_m(ref["origin"], *np.array(ln["latlon"]).T)
            u, v = project(Hi, e, n)
            lines(d, np.stack([u * 3, v * 3], axis=1), color, 2)
    label(d, (8, 8), "reference cyan, candidate magenta", (255, 255, 255), 14)
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--png")
    ap.add_argument("--floor", type=int, default=0)
    a = ap.parse_args()
    origin = _meta(a.cam)["center"]
    cand, ref = ({**yaml.safe_load(open(f)), "origin": origin} for f in (a.cand, a.ref))
    res = {"score": compare(a.cam, cand, ref)}
    if a.floor:
        res["noise_floor"] = floor(a.cam, ref, a.floor)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.png:
        overlay(a.cam, cand, ref, a.png)


if __name__ == "__main__":
    main()
