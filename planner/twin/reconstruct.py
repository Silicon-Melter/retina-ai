"""Continuous traffic from a site twin's observation log: anonymous detections linked into smooth vehicle paths, offline.

    python -m twin.reconstruct --obs data/site_9001/observations/20261207.jsonl --from 16:27:05 --to 17:00:10
        --out data/site_9001/reconstruct/tracks_20261207.jsonl [--config config/site_9001.yaml]

The observations carry class and position only (no ids, by design), so the live twin could not tell one car from the
next. Offline, each detection is linked to the one before it: a constant-velocity Kalman filter per vehicle predicts
where it is at the next observation and detections are assigned by the Hungarian method within a gate that grows with
the time step (`GATE_M` + `MAX_SPEED` x dt). A vehicle survives `MAX_MISS_S` without a detection; tracks shorter than
`MIN_S` or with fewer than `MIN_HITS` detections are dropped (flicker). Each track is then smoothed (Rauch-Tung-Striebel)
and pulled onto the centre line of the nearest lane that runs its way (within `SNAP_M`), its class is the majority
vote, and a moving track is extended `EXTEND_S` along its lanes before it was first seen and after it was last seen,
so vehicles drive into and out of the camera's view instead of appearing at its edge (only for tracks that
begin or end within `EDGE_M` of the view's edge: one lost inside the view is not extended). Output: one frame per 1/hz s,
{"t": unix s, "vehicles": [[id, cls, lon, lat, angle, speed(, opacity)], ...]}, the twin's frame format
(opacity, while a vehicle fades in or out over `FADE_S`, is read by twin/web/app.js). Positions only; this is
a reconstruction of what the camera saw, not new data.
"""
import argparse
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import sumolib
from scipy.interpolate import UnivariateSpline
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point, Polygon

from cams import geo
from planner.netcfg import ROOT, load

GATE_M, MAX_SPEED = 2.5, 10.0     # match gate: GATE_M + MAX_SPEED * dt (m)
SPAWN_M, DUP_M = 3.0, 2.0          # no new track this close to a live one; of two live tracks this close, the younger ends
MAX_MISS_S = 2.5                   # a track lives this long without a detection
MIN_S, MIN_HITS = 1.0, 3           # shorter tracks are flicker
STITCH_MOVING_S, STITCH_STAND_S = 6.0, 30.0   # a vehicle the detector missed: pieces joined across gaps this long
STAND_V = 1.0                      # (m/s) a piece ending slower than this is a standing (queued) vehicle
Q, R = 4.0, 1.0                    # process noise (m/s^2)^2 and detection noise (m)^2: positions are rounded to ~1 m
SNAP_M, SNAP_DEG = 3.5, 40         # pulled onto a lane within this distance and heading
EXTEND_S, EXTEND_MIN_V = 6.0, 2.5  # extension along the lanes for tracks moving at least this fast (m/s)
STAND_M = 3.0                      # a track that moved less than this in all faces its lane
STRAIGHT_S = 3.0                   # where no lane is found, a moving end goes straight on this long
FADE_S = 1.0                       # vehicles fade in and out over this long
EDGE_M = 12.0                      # ... and only where they enter or leave the view: within this of its edge
LANE_SWITCH_M = 1.5               # another lane must be this much closer before a vehicle changes lane
SIGMA_M, EASE_S = 1.2, 1.0         # spline residual (m); lane corrections eased over this long
SNAP = False                       # pull paths onto lane centre lines (off: the lanes have no shape inside junctions
                                   # and on the crossing, so snapping on and off there jolted the speed)
STOP_V = 0.6                       # below this a vehicle is standing: its heading is held


def read(path, t0, t1):
    """[(unix s, [(lon, lat, cls), ...]), ...] of the observations with view_ok between wall times t0 and t1."""
    out = []
    for line in open(path):
        r = json.loads(line)
        t = datetime.fromisoformat(r["ts"]).timestamp()
        if t0 <= t <= t1 and r.get("view_ok"):
            out.append((t, [(o["lon"], o["lat"], o["cls"]) for o in r["objects"]]))
    return sorted(out)


class Track:
    def __init__(self, tid, t, xy, cls):
        self.id, self.t_last = tid, t
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([R, R, 25.0, 25.0])
        self.hist = [(t, self.x.copy(), self.P.copy(), None, None)]  # (t, x, P, x_pred, P_pred) for the smoother
        self.obs = [(t, xy)]
        self.cls = Counter([cls])

    @staticmethod
    def F(dt):
        return np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)

    @staticmethod
    def Qm(dt):
        g = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        return g @ g.T * Q

    def predict(self, t):
        F = self.F(t - self.hist[-1][0])
        return F @ self.x, F @ self.P @ F.T + self.Qm(t - self.hist[-1][0])

    def update(self, t, xy, cls):
        xp, Pp = self.predict(t)
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        S = H @ Pp @ H.T + np.eye(2) * R
        K = Pp @ H.T @ np.linalg.inv(S)
        self.x = xp + K @ (np.array(xy) - H @ xp)
        self.P = (np.eye(4) - K @ H) @ Pp
        self.hist.append((t, self.x.copy(), self.P.copy(), xp, Pp))
        self.obs.append((t, xy))
        self.cls[cls] += 1
        self.t_last = t

    def smooth(self):
        """Rauch-Tung-Striebel: [(t, x, y, vx, vy)] at the detection times."""
        xs = [h[1] for h in self.hist]
        for k in range(len(self.hist) - 2, -1, -1):
            t, x, P = self.hist[k][:3]
            t1, _, _, xp1, Pp1 = self.hist[k + 1]
            C = P @ self.F(t1 - t).T @ np.linalg.inv(Pp1)
            xs[k] = x + C @ (xs[k + 1] - xp1)
        return [(h[0], *x) for h, x in zip(self.hist, xs)]


def track(frames, net):
    """Link the detections of `frames` into tracks (net x, y)."""
    live, done, n = [], [], 0
    for t, objs in frames:
        dets = [(net.convertLonLat2XY(lon, lat), cls) for lon, lat, cls in objs]
        for tr in [tr for tr in live if t - tr.t_last > MAX_MISS_S]:
            live.remove(tr)
            done.append(tr)
        matched = set()
        if live and dets:
            cost = np.full((len(live), len(dets)), 1e6)
            for i, tr in enumerate(live):
                xp, _ = tr.predict(t)
                gate = GATE_M + MAX_SPEED * (t - tr.t_last)
                for j, (xy, _) in enumerate(dets):
                    d = math.hypot(xp[0] - xy[0], xp[1] - xy[1])
                    if d <= gate:
                        cost[i, j] = d
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e6:
                    live[i].update(t, dets[j][0], dets[j][1])
                    matched.add(j)
        preds = [tr.predict(t)[0][:2] for tr in live]
        for j, (xy, cls) in enumerate(dets):           # a second box on a vehicle already tracked starts nothing
            if j not in matched and all(math.hypot(p[0] - xy[0], p[1] - xy[1]) > SPAWN_M for p in preds):
                live.append(Track(n, t, xy, cls))
                n += 1
        fresh = [tr for tr in live if tr.t_last == t]   # two tracks on one vehicle: the younger one ends
        for a in fresh:
            for b in fresh:
                if a.id < b.id and b in live and math.hypot(*(a.x[:2] - b.x[:2])) < DUP_M:
                    live.remove(b)
                    done.append(b)
    done += live
    return [tr for tr in stitch(done) if len(tr.obs) >= MIN_HITS and tr.obs[-1][0] - tr.obs[0][0] >= MIN_S]


def stitch(trs):
    """Join the pieces of one vehicle the detector lost for a while: piece B starting after piece A ended, where A
    would have driven (moving: within 3 m + 2 m/s of the gap, same direction, gap <= STITCH_MOVING_S) or where A stood
    (standing: within 3 m, gap <= STITCH_STAND_S). Cheapest pairs first, each end used once; joined pieces are filtered
    again from their detections."""
    pairs = []
    for a in trs:
        ta, (xa, ya) = a.obs[-1]
        va = a.x[2:]
        sa = math.hypot(*va)
        for b in trs:
            gap = b.obs[0][0] - ta
            if b is a or gap <= 0 or gap > (STITCH_STAND_S if sa < STAND_V else STITCH_MOVING_S):
                continue
            (xb, yb) = b.obs[0][1]
            if sa < STAND_V:
                cost = math.hypot(xb - xa, yb - ya)
                ok = cost <= 3.0
            else:
                cost = math.hypot(xb - (xa + va[0] * gap), yb - (ya + va[1] * gap))
                vb = b.hist[min(2, len(b.hist) - 1)][1][2:]
                same_way = math.hypot(*vb) < STAND_V or (va @ vb) / (sa * math.hypot(*vb)) > 0.7
                ok = cost <= 3.0 + 2.0 * gap and same_way
            if ok:
                pairs.append((cost + gap, a.id, b.id))
    nxt, prv = {}, {}
    for _, i, j in sorted(pairs):
        if i not in nxt and j not in prv:
            nxt[i], prv[j] = j, i
    by_id, out = {tr.id: tr for tr in trs}, []
    for tr in trs:
        if tr.id in prv:
            continue
        obs, cls, k = list(tr.obs), Counter(tr.cls), tr.id
        while k in nxt:
            k = nxt[k]
            obs += by_id[k].obs
            cls += by_id[k].cls
        if k == tr.id:
            out.append(tr)
            continue
        t0, xy0 = obs[0]
        joined = Track(tr.id, t0, xy0, "car")
        for t, xy in obs[1:]:
            joined.update(t, xy, "car")
        joined.cls = cls
        out.append(joined)
    return out


class Lanes:
    """Ground-level car lanes near the site: nearest lane running a given way, and walking along lanes."""

    def __init__(self, net, center, radius=400):
        self.net = net
        self.lanes = [ln for e in net.getEdges() if e.allows("passenger") and e.getParam("bridge", "no") == "no"
                      and int(e.getParam("layer", "0")) <= 0 for ln in e.getLanes()
                      if min(math.dist(center, p) for p in ln.getShape()) < radius]
        self.box = {ln: (min(x for x, _ in ln.getShape()) - SNAP_M, min(y for _, y in ln.getShape()) - SNAP_M,
                         max(x for x, _ in ln.getShape()) + SNAP_M, max(y for _, y in ln.getShape()) + SNAP_M)
                    for ln in self.lanes}

    @staticmethod
    def _proj(shape, p):
        """(distance, s along, point, heading deg) of p's projection on a polyline."""
        best, run = None, 0.0
        for (x0, y0), (x1, y1) in zip(shape, shape[1:]):
            dx, dy = x1 - x0, y1 - y0
            seg = math.hypot(dx, dy) or 1e-9
            f = max(0.0, min(1.0, ((p[0] - x0) * dx + (p[1] - y0) * dy) / seg ** 2))
            q = (x0 + f * dx, y0 + f * dy)
            d = math.dist(p, q)
            if best is None or d < best[0]:
                best = (d, run + f * seg, q, math.degrees(math.atan2(dx, dy)) % 360)
            run += seg
        return best

    def snap(self, p, heading, prev=None):
        """The nearest lane point within SNAP_M whose lane runs within SNAP_DEG of heading: (lane, s, point, lane
        heading). prev (the vehicle's last lane) is kept unless another lane is LANE_SWITCH_M closer, so position noise
        does not make it hop between neighbouring lanes."""
        best, keep = None, None
        for ln in self.lanes:
            x0, y0, x1, y1 = self.box[ln]
            if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1):
                continue
            d, s, q, h = self._proj(ln.getShape(), p)
            if d <= SNAP_M and abs((h - heading + 180) % 360 - 180) <= SNAP_DEG:
                if best is None or d < best[0]:
                    best = (d, ln, s, q, h)
                if ln is prev:
                    keep = (d, ln, s, q, h)
        if keep and best and keep[0] - best[0] < LANE_SWITCH_M:
            best = keep
        return best and best[1:]

    def walk(self, lane, s, dist):
        """Point and heading `dist` m from s along lane (negative: back), continuing onto the straightest next (or
        previous) lane; None where the lanes run out."""
        while True:
            length = lane.getLength()
            if 0 <= s + dist <= length:
                shape, run, target = lane.getShape(), 0.0, s + dist
                for (x0, y0), (x1, y1) in zip(shape, shape[1:]):
                    seg = math.hypot(x1 - x0, y1 - y0) or 1e-9
                    if run + seg >= target:
                        f = (target - run) / seg
                        return (x0 + f * (x1 - x0), y0 + f * (y1 - y0)), math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360
                    run += seg
                return shape[-1], 0.0
            if dist > 0:
                dist -= length - s
                nxt = [c.getToLane() for c in lane.getOutgoing()]
                if not nxt:
                    return None
                lane, s = min(nxt, key=lambda ln: abs((self._head(ln, 0) - self._head(lane, -1) + 180) % 360 - 180)), 0.0
            else:
                dist += s
                prv = list(lane.getIncoming())               # sumolib: the lanes themselves
                if not prv:
                    return None
                lane = min(prv, key=lambda ln: abs((self._head(ln, -1) - self._head(lane, 0) + 180) % 360 - 180))
                s = lane.getLength()

    @staticmethod
    def _head(lane, end):
        sh = lane.getShape()
        (x0, y0), (x1, y1) = (sh[0], sh[1]) if end == 0 else (sh[-2], sh[-1])
        return math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360


def paths(tracks, lanes, view=None, hz=10.0):
    """Per track: its class and [(t, x, y, heading, speed)] at hz. The detections are fitted with a smoothing spline
    (residual ~SIGMA_M, the rounding and box noise), sampled at hz, kept on the centre line of their lane (with
    hysteresis) and eased over EASE_S so a lane correction never jumps; heading follows the motion and is held while
    the vehicle stands. A moving end is extended EXTEND_S along its lanes (the stitching has joined the pieces of one
    vehicle, so what is left are arrivals and departures); `view` is kept for reference only."""
    out = []
    for tr in tracks:
        ts = np.array([t for t, _ in tr.obs])
        xy = np.array([p for _, p in tr.obs])
        ts, keep = np.unique(ts, return_index=True)
        xy = xy[keep]
        tt = np.arange(ts[0], ts[-1] + 1e-9, 1 / hz)
        if len(ts) >= 4:
            sx = UnivariateSpline(ts, xy[:, 0], k=3, s=len(ts) * SIGMA_M ** 2)
            sy = UnivariateSpline(ts, xy[:, 1], k=3, s=len(ts) * SIGMA_M ** 2)
            X, Y = sx(tt), sy(tt)
        else:
            X, Y = np.interp(tt, ts, xy[:, 0]), np.interp(tt, ts, xy[:, 1])
        n = max(1, int(EASE_S * hz))
        heads, lane, held = [], None, None
        for k in range(len(tt)):                        # heading from the motion, then the lane's centre line
            a, b = max(0, k - 2), min(len(tt) - 1, k + 2)
            dx, dy = X[b] - X[a], Y[b] - Y[a]
            v = math.hypot(dx, dy) / max(tt[b] - tt[a], 1e-6)
            h = math.degrees(math.atan2(dx, dy)) % 360 if v >= STOP_V else held
            held = h if h is not None else held
            heads.append((h, v))
            if h is not None and SNAP:
                sn = lanes.snap((X[k], Y[k]), h, lane)
                if sn:
                    lane, _, (X[k], Y[k]), _ = sn
        kern = np.ones(n) / n                           # ease the snapped positions (lane changes, junctions)
        pad = lambda z: np.concatenate([np.full(n, z[0]), z, np.full(n, z[-1])])  # noqa: E731
        Xs, Ys = (np.convolve(pad(z), kern, mode="same")[n:-n] for z in (X, Y))
        pts, held = [], next((h for h, _ in heads if h is not None), 0.0)
        for k in range(len(tt)):
            a, b = max(0, k - 2), min(len(tt) - 1, k + 2)
            dx, dy = Xs[b] - Xs[a], Ys[b] - Ys[a]
            v = math.hypot(dx, dy) / max(tt[b] - tt[a], 1e-6)
            if v >= STOP_V:
                held = math.degrees(math.atan2(dx, dy)) % 360
            pts.append((float(tt[k]), float(Xs[k]), float(Ys[k]), held, v))
        ext = []
        for end, sign in ((0, -1), (-1, 1)):
            t, x, y, h, v = pts[end]
            if v < EXTEND_MIN_V:
                continue
            sn = lanes.snap((x, y), h)
            if not sn:                                  # no lane here (junction, crossing): straight on
                a = math.radians(h)
                for k in range(1, int(STRAIGHT_S * hz) + 1):
                    d = sign * v * k / hz
                    ext.append((t + sign * k / hz, x + math.sin(a) * d, y + math.cos(a) * d, h, v))
                continue
            ln, s = sn[0], sn[1]
            for k in range(1, int(EXTEND_S * hz) + 1):
                w = lanes.walk(ln, s, sign * v * k / hz)
                if w is None:
                    break
                ext.append((t + sign * k / hz, w[0][0], w[0][1], w[1], v))
        if math.dist(xy[0], xy[-1]) < STAND_M:          # never really moved: face the nearest lane, not the noise
            sn = min(((lanes._proj(ln.getShape(), (Xs[0], Ys[0])), ln) for ln in lanes.lanes), key=lambda q: q[0][0])
            pts = [(t, x, y, sn[0][3], v) for t, x, y, _, v in pts]
        out.append((tr.id, tr.cls.most_common(1)[0][0], sorted(pts + ext)))
    return dedupe(out)


def dedupe(paths_):
    """Two paths on one vehicle (a second box, or a piece the stitching missed): where two paths stay within DUP_M
    for more than half of the time they share (and at least 1 s), the shorter one is dropped."""
    def at(pts):
        return {round(p[0], 1): (p[1], p[2]) for p in pts}
    pos = {tid: at(pts) for tid, _, pts in paths_}
    span = {tid: (pts[0][0], pts[-1][0]) for tid, _, pts in paths_}
    drop = set()
    order = sorted(paths_, key=lambda p: p[2][-1][0] - p[2][0][0], reverse=True)
    for i, (a, _, _) in enumerate(order):
        if a in drop:
            continue
        for b, _, _ in order[i + 1:]:
            if b in drop or span[b][0] > span[a][1] or span[b][1] < span[a][0]:
                continue
            common = pos[a].keys() & pos[b].keys()
            if len(common) < 10:
                continue
            close = sum(math.dist(pos[a][t], pos[b][t]) < DUP_M for t in common)
            if close > len(common) / 2:
                drop.add(b)
    return [p for p in paths_ if p[0] not in drop]


def frames_out(paths_, net, t0, t1, hz):
    """The twin's frames at hz between t0 and t1, positions linearly between path samples."""
    out = []
    idx = {tid: 0 for tid, _, _ in paths_}
    for k in range(int((t1 - t0) * hz) + 1):
        t = t0 + k / hz
        vs = []
        for tid, cls, pts in paths_:
            if not pts[0][0] <= t <= pts[-1][0]:
                continue
            i = idx[tid]
            while i + 1 < len(pts) - 1 and pts[i + 1][0] <= t:
                i += 1
            idx[tid] = i
            a, b = pts[i], pts[min(i + 1, len(pts) - 1)]
            f = 0.0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
            x, y = a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])
            h = (a[3] + ((b[3] - a[3] + 180) % 360 - 180) * f) % 360
            lon, lat = net.convertXY2LonLat(x, y)
            row = [f"r{tid}", cls, round(lon, 7), round(lat, 7), round(h, 1), round(a[4] + f * (b[4] - a[4]), 2)]
            alpha = min(1.0, (t - pts[0][0]) / FADE_S, (pts[-1][0] - t) / FADE_S)
            if alpha < 1:
                row.append(round(max(alpha, 0.0), 2))
            vs.append(row)
        out.append({"t": round(t, 2), "vehicles": vs})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--obs", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "config/site_9001.yaml")
    ap.add_argument("--date", default="2026-12-07")
    ap.add_argument("--from", dest="t0", required=True, help="HH:MM:SS, Bangkok time")
    ap.add_argument("--to", dest="t1", required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg, net_path, _, _ = load(a.config)
    net = sumolib.net.readNet(str(net_path), withConnections=True)
    t0, t1 = (datetime.fromisoformat(f"{a.date}T{x}+07:00").timestamp() for x in (a.t0, a.t1))
    frames = read(a.obs, t0 - 5, t1 + 5)                # a little either side, so the edges have tracks too
    trs = track(frames, net)
    lat, lon = cfg["camera_latlon"]
    calib = geo.load(str(cfg["camera"]))
    ring = geo.footprint(geo.homography(calib), calib["origin"], calib["frame"], calib.get("far_m", geo.FAR_M),
                         calib.get("k1"))
    view = Polygon([net.convertLonLat2XY(x, y) for y, x in ring])
    ps = paths(trs, Lanes(net, net.convertLonLat2XY(lon, lat)), view, a.hz)
    out = frames_out(ps, net, t0, t1, a.hz)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for fr in out:
            f.write(json.dumps(fr, separators=(",", ":")) + "\n")
    n_det = sum(len(o) for _, o in frames)
    print(json.dumps({"observations": len(frames), "detections": n_det, "tracks": len(trs),
                      "detections_in_tracks": sum(len(tr.obs) for tr in trs), "frames": len(out),
                      "mean_vehicles_per_frame": round(sum(len(f["vehicles"]) for f in out) / max(len(out), 1), 1)}))


if __name__ == "__main__":
    main()
