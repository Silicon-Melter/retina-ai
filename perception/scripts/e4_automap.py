"""E4: map each count line's directions to SUMO edges without a person (docs/e4/count_lines.yaml).

    python scripts/e4_automap.py fit       # camera poses -> docs/e4/camera_poses.yaml
    python scripts/e4_automap.py map       # count-line directions -> sumo_edge in count_lines.yaml (notes say "auto")

Each archive camera is a BMA web camera (docs/e4/web_cameras.yaml: web id, BMA lat/lon). Its ground mapping is:
- the web camera's calibration in ../planner/calib/<id>.yaml when there is one (the archive frame is the same
  view at 1920x1080; the web frame is 352x288), else
- a pinhole pose fitted to the camera's own vehicle tracks (data/e4/det, 11 Nov 08:00 and 13:00): yaw, pitch, focal
  length, height and position around the BMA point are searched so the tracks' ground points fall on SUMO lanes and
  move along them (score = sum over track steps of exp(-(d / 3 m)^2) * max(0, cos(heading difference))). A coarse grid
  and then a local refinement; the score margin over the best pose with a yaw 30+ deg away is the confidence.
A line direction maps to the edge that most of its crossing tracks' ground points (+- VOTE_S of the crossing) lie on and
move along. Its share of those votes is written next to it; low shares are the ones for a person to look at.
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import sumolib
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "planner"))
from cams.geo import camera, homography, latlon_to_m, m_to_latlon  # noqa: E402
from perception.count import crossings, track  # noqa: E402

LINES = ROOT / "docs/e4/count_lines.yaml"
CAMS = ROOT / "docs/e4/web_cameras.yaml"
POSES = ROOT / "docs/e4/camera_poses.yaml"
DET = ROOT / "data/e4/det"
CALIB = ROOT.parent / "planner/calib"
NET = ROOT.parent / "planner/data/net/huachiew_wide_real.net.xml"
FRAME = (1920, 1080)
WEB = (352, 288)
DAY, WINDOWS = "2026-11-11", ("0800", "1300")
GRID_M, RADIUS_M = 1.0, 150      # lane field: 1 m cells, 150 m around the BMA point
SIGMA_M = 3.0
VOTE_S = 1.0                     # track points within this many seconds of the crossing vote


def lanes_near(net, origin, r=RADIUS_M):
    """[(edge id, lane shape as local metres (n, 2))] of passenger lanes within r of origin."""
    x0, y0 = net.convertLonLat2XY(origin[1], origin[0])
    out = []
    for e, _ in net.getNeighboringEdges(x0, y0, r):
        if e.getID().startswith(":") or not e.allows("passenger"):
            continue
        for lane in e.getLanes():
            ll = [net.convertXY2LonLat(x, y) for x, y in lane.getShape()]
            out.append((e.getID(), np.column_stack(latlon_to_m(origin, [p[1] for p in ll], [p[0] for p in ll]))))
    return out


def lane_field(lanes, r=RADIUS_M):
    """(distance to the nearest lane centre (m), heading of that lane (rad, compass), edge index) on a grid of
    GRID_M cells covering +-r; edge index -1 where no lane is near."""
    n = int(2 * r / GRID_M)
    label = np.zeros((n, n), np.int32)          # 1 + segment index along each lane polyline
    segs = []
    for k, (eid, pts) in enumerate(lanes):
        for a, b in zip(pts[:-1], pts[1:]):
            segs.append((k, math.atan2(b[0] - a[0], b[1] - a[1])))
            pa = ((a + r) / GRID_M).astype(int)
            pb = ((b + r) / GRID_M).astype(int)
            cv2.line(label, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), len(segs), 1)
    dist, idx = cv2.distanceTransformWithLabels((label == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    # map each cell's nearest zero pixel back to its segment
    # DIST_LABEL_PIXEL numbers the zero pixels (the lane pixels here) 1, 2, ... in raster order
    zy, zx = np.nonzero(label)
    seg_of_label = np.zeros(len(zy) + 1, np.int32)
    seg_of_label[1:] = label[zy, zx] - 1
    seg = seg_of_label[idx]
    heading = np.array([h for _, h in segs])[seg]
    edge = np.array([k for k, _ in segs])[seg]
    return dist * GRID_M, heading, edge


def track_steps(cam):
    """(p (n, 2) bottom-centre pixels, d (n, 2) pixel step to the point ~1 s later, track ids) of the camera's
    tracks in the fit windows."""
    ps, ds, ks = [], [], []
    for w in WINDOWS:
        f = DET / f"{cam}_{DAY}_{w}.parquet"
        t = track(pd.read_parquet(f))
        ts = pd.to_datetime(t.t)
        t["u"], t["v"], t["s"] = (t.x1 + t.x2) / 2, t.y2, (ts - ts.min()).dt.total_seconds()
        for k, g in t.groupby("track"):
            if len(g) < 6:
                continue
            u, v, s = g.u.to_numpy(), g.v.to_numpy(), g.s.to_numpy()
            j = np.searchsorted(s, s + 1.0)
            ok = j < len(s)
            if not ok.any():
                continue
            step = np.column_stack([u[j[ok]] - u[ok], v[j[ok]] - v[ok]])
            moving = np.hypot(*step.T) > 8
            ps.append(np.column_stack([u[ok], v[ok]])[moving])
            ds.append(step[moving])
            ks.append(np.full(moving.sum(), hash((w, k)) % (2 ** 31)))
    return np.concatenate(ps), np.concatenate(ds), np.concatenate(ks)


def to_ground(Hm, uv):
    """Ground metres of pixels through an image -> ground homography; nan where the ray misses the ground."""
    p = np.column_stack([uv, np.ones(len(uv))]) @ Hm.T
    w = np.where(p[:, 2] > 1e-9, p[:, 2], np.nan)
    return p[:, :2] / w[:, None]


def pose_h(q, frame=FRAME):
    """Image -> ground homography of pose q = (x, y, h, yaw, pitch, f)."""
    pose = dict(zip(("x", "y", "h", "yaw", "pitch", "f"), q), roll=0.0, aspect=1.0)
    K, R, C = camera(pose, frame)
    return np.linalg.inv(K @ np.column_stack([R[:, 0], R[:, 1], -R @ C]))


def score(Hm, p, d, field, r=RADIUS_M):
    """Sum over steps of exp(-(dist / SIGMA)^2) * max(0, cos(heading - lane heading)); also the per-step edge index."""
    dist, heading, edge = field
    g, g2 = to_ground(Hm, p), to_ground(Hm, p + d)
    n = dist.shape[0]
    ij = np.floor((g + r) / GRID_M)
    ok = np.isfinite(ij).all(1) & np.isfinite(g2).all(1) & (ij >= 0).all(1) & (ij < n).all(1)
    ok &= np.hypot(*(g2 - g).T) < 25         # a step of more than 25 m in 1 s is a pose that stretches the ground
    s = np.zeros(len(p))
    e = np.full(len(p), -1)
    i, j = ij[ok, 1].astype(int), ij[ok, 0].astype(int)
    v = g2[ok] - g[ok]
    cos = np.cos(np.arctan2(v[:, 0], v[:, 1]) - heading[i, j])
    s[ok] = np.exp(-(dist[i, j] / SIGMA_M) ** 2) * np.clip(cos, 0, None)
    e[ok] = np.where(dist[i, j] < 2 * SIGMA_M, edge[i, j], -1)
    return s.sum(), e


# Search ranges, from the two calibrated web cameras at these junctions (1768: hfov ~55 deg, pitch 22, pole ~24 m
# from the BMA point; 1782: hfov ~50, pitch 21, ~16 m): wider than both, but no telephoto or top-down poses.
BOUNDS = {"x": (-45, 45), "y": (-45, 45), "h": (6, 25), "yaw": (-720, 720), "pitch": (10, 40), "hfov": (40, 80)}


def q_of(x, y, h, yaw, pitch, hfov):
    return (x, y, h, yaw, pitch, FRAME[0] / 2 / math.tan(math.radians(hfov / 2)))


def fit_pose(p, d, field):
    """Grid search then Nelder-Mead (inside BOUNDS) over (x, y, h, yaw, pitch, hfov); returns (pose q, best score per
    step, best grid score per step with a yaw 30+ deg away)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(0)
    sub = rng.choice(len(p), min(len(p), 4000), replace=False)
    ps, ds = p[sub], d[sub]
    grid = []
    for yaw in range(0, 360, 5):
        for pitch in (15, 22, 30):
            for hfov in (45, 55, 70):
                for h in (8, 15):
                    for x in range(-40, 41, 20):
                        for y in range(-40, 41, 20):
                            v = (x, y, h, yaw, pitch, hfov)
                            grid.append((score(pose_h(q_of(*v)), ps, ds, field)[0], v))
    grid.sort(key=lambda t: -t[0])
    lo = np.array([b[0] for b in BOUNDS.values()])
    hi = np.array([b[1] for b in BOUNDS.values()])

    def neg(v):
        return -score(pose_h(q_of(*np.clip(v, lo, hi))), ps, ds, field)[0]
    refined = []
    for _, v0 in grid[:5]:
        res = minimize(neg, v0, method="Nelder-Mead", options={"xatol": 0.5, "fatol": 0.5, "maxiter": 800})
        refined.append((-res.fun, tuple(np.clip(res.x, lo, hi))))
    refined.sort(key=lambda t: -t[0])
    sc, v = refined[0]
    other = max((g for g, vv in grid if abs((vv[3] - v[3] + 180) % 360 - 180) >= 30), default=0.0)
    return q_of(*v), sc / len(sub), other / len(sub)


def register(cam, web):
    """(archive pixel -> web pixel homography, inliers): SIFT between the archive reference frame scaled to the web size
    and the web camera's daytime frames (data/e4/webcam/<web>/, from the recorded days), best frame by inliers. The
    archive view can sit a few percent off the web view (1768: 20 web px)."""
    scale = np.diag([WEB[0] / FRAME[0], WEB[1] / FRAME[1], 1.0])
    sift = cv2.SIFT_create()
    best = (None, 0)
    refs = [ROOT / f"data/e4/views/{cam}/00001.jpg", ROOT / f"data/e4/views/{cam}_1300/00001.jpg"]  # 08:00 can glare
    for ref, f in [(r, f) for r in refs if r.exists() for f in sorted((ROOT / f"data/e4/webcam/{web}").glob("*.jpg"))[::10]]:
        a = cv2.resize(cv2.imread(str(ref), 0), WEB, interpolation=cv2.INTER_AREA)
        ka, da = sift.detectAndCompute(a, None)
        kw, dw = sift.detectAndCompute(cv2.imread(str(f), 0), None)
        if dw is None or len(kw) < 8:
            continue
        good = [m for m, n in cv2.BFMatcher().knnMatch(da, dw, k=2) if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            continue
        H, inl = cv2.findHomography(np.float32([ka[g.queryIdx].pt for g in good]),
                                    np.float32([kw[g.trainIdx].pt for g in good]), cv2.RANSAC, 3.0)
        if H is not None and inl.sum() > best[1]:
            best = (H, int(inl.sum()))
    if best[0] is None or best[1] < 12:
        raise RuntimeError(f"{cam}: no registration to web camera {web} (best {best[1]} inliers)")
    return best[0] @ scale, best[1]


def ground_map(cam, c, poses):
    """(image -> ground homography around (c.lat, c.lon), source): the web camera's calibration when there is one,
    else the fitted pose."""
    origin = (c["lat"], c["lon"])
    f = CALIB / f"{c['web']}.yaml"
    if f.exists():
        cal = yaml.safe_load(f.read_text())
        dx, dy = latlon_to_m(origin, *cal["origin"])
        shift = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])
        reg, n = register(cam, c["web"])
        state = "reviewed" if cal.get("reviewed") else "not reviewed"
        return shift @ homography(cal) @ reg, f"calibration of web camera {c['web']} ({state}; {n} SIFT inliers)"
    q = poses[cam]["pose"]
    return pose_h([q[k] for k in ("x", "y", "h", "yaw", "pitch", "f")]), \
        f"pose fitted to tracks (score {poses[cam]['score']} vs {poses[cam]['score_30deg_off']} at 30+ deg)"


def votes(Hm, field, lanes, line, direction, site_ch):
    """{edge id: votes} of the ground points (+-VOTE_S around the crossing) of the tracks crossing line in direction:
    a point votes for the lane it is within 2 sigma of when it moves along that lane (cos > 0.5)."""
    dist, heading, edge = field
    out = {}
    for w in WINDOWS:
        t = track(pd.read_parquet(DET / f"{site_ch}_{DAY}_{w}.parquet"))
        ts = pd.to_datetime(t.t)
        t["s"] = (ts - ts.min()).dt.total_seconds()
        t["u"], t["v"] = (t.x1 + t.x2) / 2, t.y2
        for k, tc, _, d in crossings(t, line):
            if d != direction:
                continue
            g = t[t.track == k]
            sc = g.s[g.t == tc].iloc[0]
            g = g[(g.s - sc).abs() <= VOTE_S]
            if len(g) < 3:
                continue
            uv = g[["u", "v"]].to_numpy()
            gr = to_ground(Hm, uv)
            mv = np.gradient(gr, axis=0)
            n = dist.shape[0]
            for (x, y), (vx, vy) in zip(gr, mv):
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                i, j = int((y + RADIUS_M) / GRID_M), int((x + RADIUS_M) / GRID_M)
                if not (0 <= i < n and 0 <= j < n) or dist[i, j] > 2 * SIGMA_M or math.hypot(vx, vy) < 0.05:
                    continue
                if math.cos(math.atan2(vx, vy) - heading[i, j]) > 0.5:
                    eid = lanes[edge[i, j]][0]
                    out[eid] = out.get(eid, 0) + 1
    return out


def flow(Hm, line, direction, site_ch):
    """(median ground point (m), median compass heading (deg), steps) of the tracks crossing line in direction,
    over their points within VOTE_S of the crossing."""
    pts, hs = [], []
    for w in WINDOWS:
        t = track(pd.read_parquet(DET / f"{site_ch}_{DAY}_{w}.parquet"))
        ts = pd.to_datetime(t.t)
        t["s"] = (ts - ts.min()).dt.total_seconds()
        t["u"], t["v"] = (t.x1 + t.x2) / 2, t.y2
        for k, tc, _, d in crossings(t, line):
            if d != direction:
                continue
            g = t[t.track == k]
            sc = g.s[g.t == tc].iloc[0]
            g = g[(g.s - sc).abs() <= VOTE_S]
            if len(g) < 3:
                continue
            gr = to_ground(Hm, g[["u", "v"]].to_numpy())
            v = gr[-1] - gr[0]
            if np.isfinite(gr).all() and np.hypot(*v) > 0.5:
                pts.append(gr[len(gr) // 2])
                hs.append(math.atan2(v[0], v[1]))
    if not hs:
        return None, None, 0
    hs = np.array(hs)  # circular median via the mean direction of the unit vectors' median components
    heading = math.degrees(math.atan2(np.median(np.sin(hs)), np.median(np.cos(hs)))) % 360
    return np.median(np.array(pts), axis=0), heading, len(hs)


def nearest_edges(net, origin, point, heading, r=80):
    """[(cost, edge id, heading diff deg, distance m)] of passenger edges within r m of origin, cheapest first:
    cost = heading difference / 15 deg + distance from point / 30 m (heading decides; distance breaks ties between
    the approach and the exit of the same road)."""
    out = []
    for e, _ in net.getNeighboringEdges(*net.convertLonLat2XY(origin[1], origin[0]), r):
        if e.getID().startswith(":") or not e.allows("passenger") or e.getLength() < 1:
            continue
        ll = [net.convertXY2LonLat(x, y) for x, y in e.getShape()]
        xy = np.column_stack(latlon_to_m(origin, [q[1] for q in ll], [q[0] for q in ll]))
        dists = []
        for a, b in zip(xy[:-1], xy[1:]):
            ab = b - a
            tt = np.clip(np.dot(point - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
            dists.append((np.hypot(*(a + tt * ab - point)), math.degrees(math.atan2(ab[0], ab[1])) % 360))
        dist, h = min(dists)
        dh = abs((h - heading + 180) % 360 - 180)
        out.append((dh / 15 + dist / 30, e.getID(), round(dh), round(float(dist))))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "map"))
    ap.add_argument("--cams", help="comma list like DS-33_58 (default: all)")
    ap.add_argument("--force-fit", action="store_true", help="map: use the fitted pose even where a calibration exists")
    ap.add_argument("--dry-run", action="store_true", help="map: print, don't write count_lines.yaml")
    ap.add_argument("--net", type=Path, default=NET, help="SUMO net to map onto (default: the real-signal net)")
    a = ap.parse_args()
    net = sumolib.net.readNet(str(a.net))
    cams = yaml.safe_load(CAMS.read_text())
    poses = yaml.safe_load(POSES.read_text()) if POSES.exists() else {}
    if a.cmd == "fit":
        for cam, c in cams.items():
            if a.cams and cam not in a.cams.split(","):
                continue
            origin = (c["lat"], c["lon"])
            lanes = lanes_near(net, origin)
            field = lane_field(lanes)
            p, d, _ = track_steps(cam)
            q, s, other = fit_pose(p, d, field)
            poses[cam] = {"source": "fit to tracks", "origin": list(origin),
                          "pose": {k: round(float(v), 2) for k, v in zip(("x", "y", "h", "yaw", "pitch", "f"), q)},
                          "score": round(float(s), 3), "score_30deg_off": round(float(other), 3)}
            print(cam, poses[cam], flush=True)
        POSES.write_text("# Camera poses for E4 auto-mapping (scripts/e4_automap.py fit). Frame 1920x1080.\n"
                         + yaml.safe_dump(poses, sort_keys=False))
        return

    cfg = yaml.safe_load(LINES.read_text())
    for k, ln in cfg["lines"].items():
        cam = f"{ln['site']}_{ln['channel']}"
        if a.cams and cam not in a.cams.split(","):
            continue
        c = cams[cam]
        Hm, src = ground_map(cam, c, poses) if not a.force_fit else (pose_h([poses[cam]["pose"][q] for q in ("x", "y", "h", "yaw", "pitch", "f")]), "fit")
        fit_h = pose_h([poses[cam]["pose"][q] for q in ("x", "y", "h", "yaw", "pitch", "f")]) if cam in poses else None
        for d, m in ln["directions"].items():
            pt, h, n = flow(Hm, ln["line"], int(d), cam)
            if pt is None:
                print(k, d, "no flow", flush=True)
                continue
            cost, e, dh, dist = nearest_edges(net, (c["lat"], c["lon"]), pt, h)[0]
            name = net.getEdge(e).getName()
            if "calibration" in src:
                agree = ""
                if fit_h is not None:
                    fpt, fh, _ = flow(fit_h, ln["line"], int(d), cam)
                    fe = nearest_edges(net, (c["lat"], c["lon"]), fpt, fh)[0][1]
                    agree = "agrees" if net.getEdge(fe).getName() == name else f"disagrees ({fe})"
                conf = "high" if "(reviewed" in src and dh <= 20 else "medium" if agree == "agrees" else "low"
                how = f"{src}; track-fit pose {agree or 'not run'}"
            else:
                ratio = poses[cam]["score"] / max(poses[cam]["score_30deg_off"], 1e-9)
                conf = "medium" if ratio >= 1.1 and dh <= 20 and dist <= 30 else "low"
                how = src
            m["sumo_edge"] = e
            m["note"] = f"auto: {name or e}, {conf} confidence"
            m["auto"] = {"confidence": conf, "road": name, "heading_diff_deg": dh, "distance_m": dist,
                         "flow_heading_deg": round(h), "tracks": n, "method": how}
            print(k, d, e, name, conf, dh, dist, how, flush=True)
    if not a.dry_run:
        head = "".join(l for l in LINES.read_text().splitlines(keepends=True)[:7] if l.startswith("#"))
        LINES.write_text(head + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=120))


if __name__ == "__main__":
    main()
