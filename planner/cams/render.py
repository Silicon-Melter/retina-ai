"""Render a camera calibration for checking by eye, with no ground truth involved.

    python -m cams.render --cam 1506 --out data/render/1506 [--calib my.yaml] [--frame plate|0900|0915|0929]
        [--crop-cam u0,v0,u1,v1] [--crop-sat e0,n0,e1,n1] [--cands] [--fit-pose]

Writes into --out:
- cam.png: the frame (default: the median "clean plate" of 09:00-09:30: vehicles gone, paint visible) with a pixel
  ruler, the traffic heatmap (where vehicles stood), the SUMO lanes projected with the calibration and their road
  names, a 5 m ground grid and the points;
- sat.png: the satellite with an east/north metre grid around the origin (BMA's GPS), lanes, names, the frame's
  ground footprint, the points, the BMA pin, and the `pole` / `pose_check` positions;
- bev.png: the plate warped onto the satellite, half blended: paint and kerbs overlap when the calibration is right;
- cands.json: corner candidates (`c<n>` on the plate, `s<n>` on the satellite within 100 m), to pick instead of
  reading pixels off an image.

The calibration yaml (the review UI's format; created empty if missing) may give a point's pixel as `px` or
`cam_cand: c12` and its ground spot as `latlon`, `en: [east_m, north_m]` from the origin, or `sat_cand: s7`; the
file is updated in place with the resolved `px` and `latlon`. `pole: [east_m, north_m, height_m]` records where the
camera stands (e.g. from Street View). The calibration is the yaml's `pose` if it has one, else the homography of
its >= 4 points. `--fit-pose` fits `geo.fit_pose` to the points, starting from the pole, and saves it as
`pose_check`: a cross-check that never overrides the points.
Stdout: per-point errors, leave-one-out errors, the view direction and the bird's-eye edge score.
"""
import argparse
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image, ImageDraw, ImageFont

from cams import geo
from cams.calib_ui import _meta, default_calib, footprint, heat_png, lanes_near

PERCEPTION = geo.ROOT.parent / "perception"
W, H = 352, 288
FONT_TH = "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CAND_R = 100.0   # satellite candidates within this many metres of the origin
SCORE_R = 60.0   # bird's-eye edge score within this many metres of the origin
YELLOW, CYAN, RED, MAGENTA, ORANGE, WHITE = (255, 230, 0), (0, 255, 255), (255, 60, 60), (255, 0, 255), (255, 150, 0), (255, 255, 255)


def font(size, s=""):
    return ImageFont.truetype(FONT_TH if any("฀" <= ch <= "๿" for ch in s) else FONT, size)


def label(d, xy, s, fill, size=13):
    d.text(xy, s, fill=fill, font=font(size, s), stroke_width=2, stroke_fill=(0, 0, 0))


def plate(cam, day="2026-10-19", start="09:00", minutes=30, step=10):
    """Median of every step-th frame over the window: parked things stay, moving traffic goes."""
    out = geo.ROOT / "data" / "calib_frames" / f"{cam}_median.jpg"
    if not out.exists():
        t0 = datetime.fromisoformat(f"{day}T{start}:00+07:00")
        t1 = t0 + timedelta(minutes=minutes)
        tab = pq.read_table(PERCEPTION / f"data/raw/{cam}/{day}.parquet", columns=["jpeg"],
                            filters=[("ts", ">=", t0.isoformat()[:19]), ("ts", "<", t1.isoformat()[:19])])
        imgs = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in tab.column("jpeg").to_pylist()[::step]]
        imgs = [i for i in imgs if i is not None and i.shape == (H, W, 3)]
        cv2.imwrite(str(out), np.median(np.stack(imgs), axis=0).astype(np.uint8))
    return cv2.imread(str(out))


def corners(gray, n, min_dist):
    c = cv2.goodFeaturesToTrack(gray, n, 0.01, min_dist)
    if c is None:
        return np.zeros((0, 2))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    return cv2.cornerSubPix(gray, c.astype(np.float32), (3, 3), (-1, -1), crit).reshape(-1, 2)


def candidates(cam, img, sat, meta, origin):
    """{'c<n>': [u, v]} on the frame and {'s<n>': [east_m, north_m]} on the satellite (deterministic ids)."""
    cc = {f"c{i}": [round(float(u), 2), round(float(v), 2)]
          for i, (u, v) in enumerate(corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 200, 5), 1)}
    ox, oy = geo.latlon_to_sat(meta, *origin)
    r = int(CAND_R / meta["m_per_px"])
    x0, y0 = int(ox) - r, int(oy) - r
    g = cv2.cvtColor(sat[max(y0, 0):int(oy) + r, max(x0, 0):int(ox) + r], cv2.COLOR_BGR2GRAY)
    sc = {}
    for i, (x, y) in enumerate(corners(g, 500, 6), 1):
        lat, lon = geo.sat_to_latlon(meta, x + max(x0, 0), y + max(y0, 0))
        e, n = geo.latlon_to_m(origin, lat, lon)
        sc[f"s{i}"] = [round(float(e), 2), round(float(n), 2)]
    return cc, sc


def resolve(calib, cc, sc):
    """Fill px / latlon from cam_cand, sat_cand and en (in place). Returns True if anything changed."""
    before = json.dumps(calib["points"])
    for p in calib["points"]:
        if "cam_cand" in p:
            p["px"] = list(cc[p["cam_cand"]])
        if "sat_cand" in p:
            p["en"] = list(sc[p["sat_cand"]])
        if "en" in p:
            p["latlon"] = [float(v) for v in geo.m_to_latlon(calib["origin"], *p["en"])]
        p["px"] = [float(v) for v in p["px"]]
    return json.dumps(calib["points"]) != before


def homography(calib):
    """Image -> local metres, or None when the yaml has no pose, no lines and fewer than 4 points."""
    if calib.get("pose") or calib.get("lines") or len(calib["points"]) >= 4:
        return geo.homography(calib)
    return None


def project(Hm, a, b):
    """Apply a homography; points with w <= 0 (behind the camera) come back as nan."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    p = Hm @ np.stack([a.ravel(), b.ravel(), np.ones(a.size)])
    w = np.where(p[2] > 1e-9, p[2], np.nan)
    return (p[0] / w).reshape(a.shape), (p[1] / w).reshape(a.shape)


def en_of(calib, p):
    return np.array(geo.latlon_to_m(calib["origin"], *p["latlon"]), float)


def lines(d, pts, fill, width):
    seg = []
    for p in list(pts) + [None]:
        if p is None or not np.all(np.isfinite(p)) or max(abs(p[0]), abs(p[1])) > 1e5:
            if len(seg) > 1:
                d.line(seg, fill=fill, width=width)
            seg = []
        else:
            seg.append((float(p[0]), float(p[1])))


def names(d, items, box):
    """One label per road name per ~150 px, at a visible vertex in the middle of the lane."""
    done = []
    for name, pts in items:
        vis = [p for p in pts if np.all(np.isfinite(p)) and box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]]
        if not name or not vis:
            continue
        x, y = vis[len(vis) // 2]
        if any(n == name and math.hypot(x - a, y - b) < 150 for n, a, b in done):
            continue
        done.append((name, x, y))
        label(d, (x + 3, y - 16), name, CYAN, 13)


def cam_panel(cam, calib, Hm, img, crop, cc, show_cands):
    u0, v0, u1, v1 = crop
    s = min(1200 / (u1 - u0), 900 / (v1 - v0))
    m = (40, 26)  # left / top margins for the ruler
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    heat = cv2.imdecode(np.frombuffer(heat_png(cam), np.uint8), cv2.IMREAD_UNCHANGED)
    a = heat[:, :, 3:4] / 255.0 * 0.5
    rgb = (rgb * (1 - a) + heat[:, :, 2::-1] * a).astype(np.uint8)
    view = cv2.resize(rgb[v0:v1, u0:u1], (round((u1 - u0) * s), round((v1 - v0) * s)), interpolation=cv2.INTER_CUBIC)
    out = Image.new("RGB", (view.shape[1] + m[0], view.shape[0] + m[1]), (25, 27, 31))
    out.paste(Image.fromarray(view), m)
    d = ImageDraw.Draw(out)
    c = lambda u, v: ((np.asarray(u) - u0) * s + m[0], (np.asarray(v) - v0) * s + m[1])
    box = (m[0], m[1], out.width, out.height)
    step = next(t for t in (1, 2, 5, 10, 20, 50) if t * s >= 8)
    for u in range(math.ceil(u0 / step) * step, u1 + 1, step):
        x = c(u, 0)[0]
        big = u % (step * 5) == 0
        d.line([(x, m[1] - (8 if big else 4)), (x, m[1])], fill=WHITE)
        if big:
            label(d, (x - 8, 2), str(u), WHITE, 11)
    for v in range(math.ceil(v0 / step) * step, v1 + 1, step):
        y = c(0, v)[1]
        big = v % (step * 5) == 0
        d.line([(m[0] - (8 if big else 4), y), (m[0], y)], fill=WHITE)
        if big:
            label(d, (2, y - 7), str(v), WHITE, 11)
    if Hm is not None:
        Hi = np.linalg.inv(Hm)
        g = np.arange(-60, 61, 1.0)
        for k in range(-60, 61, 5):
            for e, n in ((np.full_like(g, k), g), (g, np.full_like(g, k))):
                lines(d, np.stack(c(*project(Hi, e, n)), axis=1), (150, 150, 150), 1)
        items = []
        for ln in lanes_near(cam):
            e, n = geo.latlon_to_m(calib["origin"], *np.array(ln["latlon"]).T)
            pts = np.stack(c(*project(Hi, e, n)), axis=1)
            lines(d, pts, CYAN, 2)
            items.append((ln["name"], pts))
        names(d, items, box)
    if show_cands:
        for k, (u, v) in cc.items():
            if u0 <= u <= u1 and v0 <= v <= v1:
                x, y = c(u, v)
                d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=RED)
                label(d, (x + 3, y - 6), k, RED, 10)
    for i, p in enumerate(calib["points"], 1):
        x, y = c(*p["px"])
        d.line([(x - 9, y), (x + 9, y)], fill=YELLOW, width=1)
        d.line([(x, y - 9), (x, y + 9)], fill=YELLOW, width=1)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=YELLOW, width=2)
        label(d, (x + 7, y + 2), str(i), YELLOW, 14)
    return out


class SatView:
    """A satellite crop given as an east/north metre box around the origin, scaled to fit ~1300 px."""

    def __init__(self, meta, sat, origin, box):
        self.meta, self.origin = meta, origin
        e0, n0, e1, n1 = box
        (xa, xb), (ya, yb) = (geo.latlon_to_sat(meta, *geo.m_to_latlon(origin, np.array([e0, e1]), np.array([n1, n0]))))
        self.x0, self.y0 = int(math.floor(xa)), int(math.floor(ya))
        self.x1, self.y1 = int(math.ceil(xb)), int(math.ceil(yb))
        self.s = 1300 / max(self.x1 - self.x0, self.y1 - self.y0)
        self.m = (46, 22)
        self.crop = np.zeros((self.y1 - self.y0, self.x1 - self.x0, 3), np.uint8)  # black beyond the image
        ya, xa = max(self.y0, 0), max(self.x0, 0)
        part = sat[ya:max(self.y1, 0), xa:max(self.x1, 0)]
        self.crop[ya - self.y0:ya - self.y0 + part.shape[0], xa - self.x0:xa - self.x0 + part.shape[1]] = part
        self.box = box

    def c(self, e, n):
        x, y = geo.latlon_to_sat(self.meta, *geo.m_to_latlon(self.origin, np.asarray(e, float), np.asarray(n, float)))
        return (x - self.x0) * self.s + self.m[0], (y - self.y0) * self.s + self.m[1]

    def size(self):
        return round((self.x1 - self.x0) * self.s), round((self.y1 - self.y0) * self.s)

    def base(self, img_rgb):
        out = Image.new("RGB", (self.size()[0] + self.m[0], self.size()[1] + self.m[1]), (25, 27, 31))
        out.paste(Image.fromarray(cv2.resize(img_rgb, self.size(), interpolation=cv2.INTER_CUBIC)), self.m)
        return out

    def grid(self, d, major_only=False):
        e0, n0, e1, n1 = self.box
        for k in range(math.ceil(e0 / 5) * 5, math.floor(e1) + 1, 5):
            if major_only and k % 10:
                continue
            (xa, xb), (ya, yb) = self.c([k, k], [n0, n1])
            d.line([(xa, ya), (xb, yb)], fill=(255, 255, 255) if k % 10 == 0 else (170, 170, 170), width=1)
            if k % 10 == 0:
                label(d, (xb - 12, 3), f"E{k:+d}", WHITE, 11)
        for k in range(math.ceil(n0 / 5) * 5, math.floor(n1) + 1, 5):
            if major_only and k % 10:
                continue
            (xa, xb), (ya, yb) = self.c([e0, e1], [k, k])
            d.line([(xa, ya), (xb, yb)], fill=(255, 255, 255) if k % 10 == 0 else (170, 170, 170), width=1)
            if k % 10 == 0:
                label(d, (2, ya - 7), f"N{k:+d}", WHITE, 11)


def pin(d, xy, color, text):
    x, y = xy
    d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=color, outline=WHITE, width=2)
    label(d, (x + 9, y - 8), text, color, 13)


def sat_panel(cam, calib, Hm, sv, sc, show_cands):
    out = sv.base(cv2.cvtColor(sv.crop, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(out)
    sv.grid(d)
    items = []
    for ln in lanes_near(cam):
        e, n = geo.latlon_to_m(calib["origin"], *np.array(ln["latlon"]).T)
        pts = np.stack(sv.c(e, n), axis=1)
        lines(d, pts, CYAN, 1)
        items.append((ln["name"], pts))
    names(d, items, (0, 0, out.width, out.height))
    if Hm is not None:
        ring = np.array([geo.latlon_to_m(calib["origin"], *ll) for ll in footprint(Hm, calib["origin"])])
        if len(ring) > 2:
            pts = np.stack(sv.c(ring[:, 0], ring[:, 1]), axis=1)
            d.polygon([tuple(p) for p in pts], outline=YELLOW, width=2)
    if show_cands:
        e0, n0, e1, n1 = sv.box
        for k, (e, n) in sc.items():
            if e0 <= e <= e1 and n0 <= n <= n1:
                x, y = sv.c(e, n)
                d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=RED)
                label(d, (x + 3, y - 6), k, RED, 10)
    pin(d, sv.c(0, 0), RED, "BMA GPS")
    if calib.get("pole"):
        pin(d, sv.c(*calib["pole"][:2]), MAGENTA, f"pole h={calib['pole'][2]:g} m")
    if calib.get("pose_check"):
        pin(d, sv.c(calib["pose_check"]["x"], calib["pose_check"]["y"]), ORANGE, "pose_check")
    for i, p in enumerate(calib["points"], 1):
        x, y = sv.c(*en_of(calib, p))
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=YELLOW, width=2)
        d.point((x, y), fill=YELLOW)
        label(d, (x + 7, y + 2), str(i), YELLOW, 14)
    return out


def warp(Hm, img, meta, origin, x0, y0, x1, y1, max_m=120.0):
    """Frame warped onto satellite pixels [x0, x1) x [y0, y1): (warped BGR, valid mask, metres from origin)."""
    xs, ys = np.meshgrid(np.arange(x0, x1, dtype=float), np.arange(y0, y1, dtype=float))
    e, n = geo.latlon_to_m(origin, *geo.sat_to_latlon(meta, xs, ys))
    u, v = project(np.linalg.inv(Hm), e, n)
    dist = np.hypot(e, n)
    ok = np.isfinite(u) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1) & (dist <= max_m)
    out = cv2.remap(img, np.nan_to_num(u, nan=-1).astype(np.float32), np.nan_to_num(v, nan=-1).astype(np.float32),
                    cv2.INTER_LINEAR)
    return out, ok, dist


def bev_panel(calib, Hm, img, sv):
    if Hm is None:
        return None
    w, ok, _ = warp(Hm, img, sv.meta, calib["origin"], sv.x0, sv.y0, sv.x1, sv.y1)
    blend = sv.crop.copy()
    blend[ok] = (0.5 * sv.crop[ok] + 0.5 * w[ok]).astype(np.uint8)
    out = sv.base(cv2.cvtColor(blend, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(out)
    sv.grid(d, major_only=True)
    for i, p in enumerate(calib["points"], 1):
        x, y = sv.c(*en_of(calib, p))
        d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=YELLOW, width=2)
        label(d, (x + 6, y + 2), str(i), YELLOW, 13)
    return out


def edge_score(calib, Hm, img, meta, sat):
    """NCC of Sobel magnitude, warped frame vs satellite, within SCORE_R of the origin (no ground truth)."""
    ox, oy = geo.latlon_to_sat(meta, *calib["origin"])
    r = int(SCORE_R / meta["m_per_px"])
    x0, y0, x1, y1 = int(ox) - r, int(oy) - r, int(ox) + r, int(oy) + r
    w, ok, dist = warp(Hm, img, meta, calib["origin"], x0, y0, x1, y1)
    ok = cv2.erode((ok & (dist <= SCORE_R)).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if ok.sum() < 500:
        return float("nan")
    mags = []
    for im in (w, sat[y0:y1, x0:x1]):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float)
        mags.append(np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1))[ok])
    a, b = (m - m.mean() for m in mags)
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def fit_pose_check(calib, Hm):
    """geo.fit_pose to the points, from the pole (or BMA's GPS at 10 m), looking where the homography looks."""
    x, y, h = calib.get("pole") or [0.0, 0.0, 10.0]
    yaw = 0.0
    if Hm is not None:
        e, n = project(Hm, [W / 2], [H * 0.8])
        if np.isfinite(e[0]):
            yaw = math.degrees(math.atan2(e[0] - x, n[0] - y)) % 360
    pose0 = calib.get("pose_check") or {"x": x, "y": y, "h": h, "yaw": yaw, "pitch": 25.0, "roll": 0.0,
                                        "f": 300.0, "aspect": 1.0}
    pose = geo.fit_pose(calib["points"], calib["origin"], pose0)
    calib["pose_check"] = {k: round(v, 3) for k, v in pose.items()}
    G = np.linalg.inv(geo.pose_homography(pose))
    print("pose_check:", ", ".join(f"{k} {v:g}" for k, v in calib["pose_check"].items()))
    if calib.get("pole"):
        print(f"  fitted position is {math.hypot(pose['x'] - x, pose['y'] - y):.1f} m from the pole")
    for i, p in enumerate(calib["points"], 1):
        u, v = project(G, *([c] for c in en_of(calib, p)))
        print(f"  point {i}: reprojection under the pose {math.hypot(u[0] - p['px'][0], v[0] - p['px'][1]):.1f} px")


def report(calib, Hm):
    pts = calib["points"]
    loo = geo.loo_errors(pts, calib["origin"]) if not calib.get("pose") and len(pts) >= 5 else [None] * len(pts)
    print(f"{'#':>3} {'px (u, v)':>16} {'en (m)':>16} {'reproj px':>9} {'ground m':>8} {'LOO m':>6}  note")
    Hi = np.linalg.inv(Hm) if Hm is not None else None
    for i, (p, l) in enumerate(zip(pts, loo), 1):
        en = en_of(calib, p)
        rp = gm = float("nan")
        if Hm is not None:
            u, v = project(Hi, [en[0]], [en[1]])
            rp = math.hypot(u[0] - p["px"][0], v[0] - p["px"][1])
            e, n = project(Hm, [p["px"][0]], [p["px"][1]])
            gm = math.hypot(e[0] - en[0], n[0] - en[1])
        print(f"{i:>3} {p['px'][0]:7.1f},{p['px'][1]:7.1f} {en[0]:7.1f},{en[1]:7.1f} {rp:9.1f} {gm:8.2f} "
              f"{'-' if l is None else f'{l:.2f}':>6}  {p.get('note', '')}")
    if Hm is not None:
        e, n = project(Hm, [W / 2, W / 2], [H - 1, H / 2])
        if np.all(np.isfinite(e)):
            print(f"view: bottom-centre pixel lands {math.hypot(e[0], n[0]):.0f} m from the origin, image centre "
                  f"{math.hypot(e[1], n[1]):.0f} m at bearing {math.degrees(math.atan2(e[1], n[1])) % 360:.0f} deg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib")
    ap.add_argument("--frame", default="plate")
    ap.add_argument("--crop-cam")
    ap.add_argument("--crop-sat")
    ap.add_argument("--cands", action="store_true")
    ap.add_argument("--fit-pose", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = _meta(a.cam)
    sat = cv2.imread(str(geo.ROOT / "data" / "sat" / f"{a.cam}.png"))
    img = plate(a.cam) if a.frame == "plate" else cv2.imread(str(geo.ROOT / f"data/calib_frames/{a.cam}_{a.frame}.jpg"))
    pl = plate(a.cam)
    if a.calib and Path(a.calib).exists():
        calib = yaml.safe_load(Path(a.calib).read_text())
    else:
        calib = default_calib(a.cam)
    calib["origin"] = meta["center"]
    cc, sc = candidates(a.cam, pl, sat, meta, calib["origin"])
    (out / "cands.json").write_text(json.dumps({"cam": cc, "sat": sc}))
    changed = resolve(calib, cc, sc)
    Hm = homography(calib)
    if a.fit_pose:
        if len(calib["points"]) < 4:
            raise SystemExit("--fit-pose needs at least 4 points")
        fit_pose_check(calib, Hm)
        changed = True
    if a.calib and (changed or not Path(a.calib).exists()):
        Path(a.calib).write_text(yaml.safe_dump(calib, sort_keys=False, allow_unicode=True))

    crop = tuple(int(v) for v in a.crop_cam.split(",")) if a.crop_cam else (0, 0, W, H)
    cam_panel(a.cam, calib, Hm, img, crop, cc, a.cands).save(out / "cam.png")
    if a.crop_sat:
        box = tuple(float(v) for v in a.crop_sat.split(","))
    else:
        ens = [np.zeros(2)] + [en_of(calib, p) for p in calib["points"]]
        if calib.get("pole"):
            ens.append(np.array(calib["pole"][:2]))
        if Hm is not None:
            ens += [np.array(geo.latlon_to_m(calib["origin"], *ll)) for ll in footprint(Hm, calib["origin"], far_m=80)]
        ens = np.array(ens)
        lo, hi = ens.min(axis=0) - 10, ens.max(axis=0) + 10
        mid, half = (lo + hi) / 2, max((hi - lo).max() / 2, 30)
        box = (mid[0] - half, mid[1] - half, mid[0] + half, mid[1] + half)
    sv = SatView(meta, sat, calib["origin"], box)
    sat_panel(a.cam, calib, Hm, sv, sc, a.cands).save(out / "sat.png")
    bev = bev_panel(calib, Hm, pl, sv)
    if bev is not None:
        bev.save(out / "bev.png")
    report(calib, Hm)
    if Hm is not None:
        print(f"bird's-eye edge score (NCC of edges within {SCORE_R:g} m, higher is better): "
              f"{edge_score(calib, Hm, pl, meta, sat):.3f}")
    print("wrote", ", ".join(str(out / f) for f in ("cam.png", "sat.png", "bev.png", "cands.json")
                              if (out / f).exists()))


if __name__ == "__main__":
    main()
