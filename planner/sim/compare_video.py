"""Explainer video of one paired comparison: the same traffic run twice, simple pre-emption (`naive`) on the left,
the planner's early greens (`planner_fixed`) on the right, after cards on the setup and the goal.

    python -m sim.run --config <cfg> --mode naive --level mid --seed 43 --fixed-end --record     (and planner_fixed)
    python -m sim.compare_video --config <cfg> --left <runs>/naive_mid_43_fixed --right <runs>/planner_fixed_mid_43_fixed
        --out data/video/compare/compare.mp4 [--speed 10] [--seeds data/wide_real/runs]

Reads record.json and metrics.json of both runs (sim.run --record). Each panel follows its ambulance on the map
(vehicles from SUMO, halting ones orange, the route's signals as coloured stop lines) above a strip of the whole route
with its 5 control points. Captions are built from the controllers' logs, not typed in. --seeds: the run folder whose
naive / planner_fixed pairs of the same level give the closing card's spread over seeds. 1280x720, H.264 via ffmpeg.
"""
import argparse
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

import cv2
import numpy as np
import sumolib
from PIL import Image, ImageDraw, ImageFont

from planner.netcfg import load
from sim.run import route_model

W, H, FPS = 1280, 720, 24
PW, MAP_H, TOP = 630, 410, 64  # panel width, map height, header height
M_PX = 0.36  # metres per pixel in the panels
BG, ROAD, ROUTE = (20, 15, 11), (64, 54, 46), (230, 200, 40)  # BGR
MOVING, HALTED, AMB, AMB_RING = (205, 190, 175), (40, 140, 255), (255, 255, 255), (60, 60, 255)
SIG = {"G": (90, 210, 60), "y": (40, 200, 240), "r": (70, 60, 230)}
SIZE = {"motorcycle": (2.2, 0.9), "bus": (12, 2.6), "truck": (8, 2.5), "delivery": (6, 2.2)}  # length, width (m)
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
WHITE, GREY, CYAN, ORANGE = (240, 240, 240), (165, 172, 182), (60, 230, 255), (255, 150, 60)  # RGB, for PIL text
_fonts = {}


def font(size, bold=False):
    if (size, bold) not in _fonts:
        _fonts[size, bold] = ImageFont.truetype(FB if bold else F, size)
    return _fonts[size, bold]


def text(img, xy, s, size, fill=WHITE, bold=False, anchor="la"):
    """Draw text on a BGR array in place (PIL for anti-aliased fonts)."""
    im = Image.fromarray(img[:, :, ::-1])
    ImageDraw.Draw(im).text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)
    img[:] = np.asarray(im)[:, :, ::-1]


def wrap(s, size, width):
    lines = [""]
    for w in s.split():
        if lines[-1] and font(size).getlength(lines[-1] + " " + w) > width:
            lines.append(w)
        else:
            lines[-1] = (lines[-1] + " " + w).strip()
    return lines


class Roads:
    """Every edge of the net as a polyline in metres with its width, drawn into any view."""

    def __init__(self, net):
        self.edges = []
        for e in net.getEdges():
            pts = np.array(e.getShape())
            self.edges.append((pts, pts.min(0), pts.max(0), e.getLaneNumber() * 3.2))

    def draw(self, img, view, colour=ROAD, scale=1.0):
        (x0, y0, x1, y1), to_px = view, view_tf(view, img.shape)
        for pts, lo, hi, width in self.edges:
            if hi[0] < x0 or lo[0] > x1 or hi[1] < y0 or lo[1] > y1:
                continue
            cv2.polylines(img, [to_px(pts)], False, colour, max(1, round(width * scale)), cv2.LINE_AA)


def view_tf(view, shape):
    x0, y0, x1, y1 = view
    sx, sy = shape[1] / (x1 - x0), shape[0] / (y1 - y0)
    return lambda p: np.round(np.c_[(p[:, 0] - x0) * sx, (y1 - p[:, 1]) * sy]).astype(np.int32)


def vehicle(img, to_px, x, y, angle, length, width, colour):
    a = math.radians(angle)
    f, s = np.array([math.sin(a), math.cos(a)]), np.array([math.cos(a), -math.sin(a)])
    c = np.array([x, y]) - f * length / 2  # SUMO's position is the front bumper
    pts = np.array([c + f * length / 2 * i + s * width / 2 * j for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
    cv2.fillPoly(img, [to_px(pts)], colour, cv2.LINE_AA)


class Run:
    """One recorded run: per-second rows, the route model and the captions from its controller's log."""

    def __init__(self, folder, net):
        rec = json.loads((folder / "record.json").read_text())
        self.metrics = json.loads((folder / "metrics.json").read_text())
        self.depart, self.vclass = rec["depart"], rec["vclass"]
        self.rows = {r["t"]: r for r in rec["steps"]}
        self.t0, self.t1 = min(self.rows), max(self.rows)
        edges = [net.getEdge(e) for e in rec["route"]]
        self.cps, _, self.cum, stop_m = route_model(net, edges)
        self.cp_m = [s[0] for s in stop_m]
        self.length = self.cum[-1]
        self.stop_xy = [net.getEdge(cp.lights[0].from_edge).getShape()[-1] for cp in self.cps]
        self.route_xy = np.array([p for e in edges for p in e.getShape()])
        self.trip = self.metrics["amb_trip_s"]
        self.arrive = None if self.trip is None else self.depart + self.trip
        self.events = []  # (t, caption)
        for ev in rec["log"]:
            t, i, kind = ev[:3]
            if kind == "serve" and len(ev) > 3:  # the planner: (t, cp, serve, predicted arrival, green start)
                arrive, green = ev[3], ev[4]
                q = self.rows.get(t, {}).get("plan", {}).get(str(i), [None])[0]
                why = (f"{q:.0f} vehicles queued need that long to leave" if q else
                       "no queue, just the start-up and safety margin")
                self.events.append((t, f"Junction {i + 1} goes green {arrive - green:.0f} s before the ambulance "
                                       f"is due: {why}"))
            elif kind == "serve":
                self.events.append((t, f"Junction {i + 1} goes green: the ambulance is within 150 m"))
            elif kind == "release":
                self.events.append((t, f"Junction {i + 1} gives its green back (not needed yet)"))
        self.stops = [t for t in sorted(self.rows) if self.halted(t)]

    def row(self, t):
        return self.rows[min(max(int(t), self.t0), self.t1)]

    def halted(self, t):
        r = self.rows.get(t)
        return r is not None and any(v[0] == "amb" and v[4] for v in r["veh"]) and t >= self.depart

    def positions(self, t):
        """Vehicles at fractional time t, moved linearly between the two recorded seconds."""
        a, b = self.row(math.floor(t)), self.row(math.floor(t) + 1)
        k = t - math.floor(t)
        nxt = {v[0]: v for v in b["veh"]}
        out = []
        for v in a["veh"]:
            w = nxt.get(v[0], v)
            if math.hypot(w[1] - v[1], w[2] - v[2]) > 40:  # teleported
                w = v
            out.append((v[0], v[1] + (w[1] - v[1]) * k, v[2] + (w[2] - v[2]) * k, v[3], v[4]))
        return out

    def caption(self, t):
        past = [c for e, c in self.events if e <= t]
        if self.arrive is not None and t >= self.arrive:
            return f"Arrived at Hua Chiew Hospital after {self.trip:.0f} s"
        if self.halted(int(t)):
            return "The ambulance is stopped in traffic"
        return past[-1] if past else ("Waiting to depart" if t < self.depart else "On its way, no help yet")


def panel(run, roads, t, centre, title, rule):
    img = np.full((H - TOP, PW, 3), BG, np.uint8)
    view = (centre[0] - PW * M_PX / 2, centre[1] - MAP_H * M_PX / 2,
            centre[0] + PW * M_PX / 2, centre[1] + MAP_H * M_PX / 2)
    m = img[:MAP_H]
    roads.draw(m, view, scale=1 / M_PX)
    to_px = view_tf(view, m.shape)
    cv2.polylines(m, [to_px(run.route_xy)], False, ROUTE, 3, cv2.LINE_AA)
    sig = run.row(t)["sig"]
    for (x, y), s in zip(run.stop_xy, sig):
        cv2.circle(m, tuple(to_px(np.array([[x, y]]))[0]), 9, SIG[s], -1, cv2.LINE_AA)
    amb_xy = None
    for vid, x, y, ang, halt in run.positions(t):
        if vid == "amb":
            amb_xy = (x, y, ang)
            continue
        length, width = SIZE.get(run.vclass.get(vid), (4.5, 1.9))
        vehicle(m, to_px, x, y, ang, length, width, HALTED if halt else MOVING)
    if amb_xy:
        vehicle(m, to_px, *amb_xy, 6.0, 2.4, AMB)
        cv2.circle(m, tuple(to_px(np.array([amb_xy[:2]]))[0]), 22, AMB_RING, 3, cv2.LINE_AA)
    m[:62] //= 3  # darken behind the title
    text(m, (12, 10), title, 20, CYAN if "RETINA" in title else ORANGE, bold=True)
    text(m, (12, 36), rule, 14, GREY)

    # the whole route as a strip: signals at the 5 junctions, the ambulance, the plan
    y, x0, x1 = MAP_H + 46, 24, PW - 24
    sx = lambda d: int(x0 + (x1 - x0) * d / run.length)
    cv2.line(img, (x0, y), (x1, y), ROAD, 6, cv2.LINE_AA)
    amb = run.row(t)["amb"]
    if run.arrive is not None and t >= run.arrive:
        amb = run.length
    if amb is not None:
        cv2.line(img, (x0, y), (sx(amb), y), ROUTE, 6, cv2.LINE_AA)
    plan = run.row(t)["plan"]
    for i, (d, s) in enumerate(zip(run.cp_m, sig)):
        cv2.circle(img, (sx(d), y), 11, SIG[s], -1, cv2.LINE_AA)
        text(img, (sx(d), y - 30), f"J{i + 1}", 13, GREY, anchor="ma")
        p = plan.get(str(i))
        if p and (amb is None or amb < d):
            ly = y + 18 + 40 * (i % 2)  # alternate rows: J3 and J4 are only 200 m apart
            text(img, (sx(d), ly), f"{p[0]:.0f} queued", 12, WHITE, anchor="ma")
            wait = p[1] - t
            text(img, (sx(d), ly + 15), "green now" if s == "G" else f"green in {wait:.0f} s" if wait > 0 else "",
                 12, GREY, anchor="ma")
    if amb is not None:
        ax = sx(amb)
        cv2.fillPoly(img, [np.array([[ax - 8, y - 20], [ax + 8, y - 20], [ax, y - 9]])], AMB, cv2.LINE_AA)
        if "pre-emption" in title and (run.arrive is None or t < run.arrive):
            cv2.line(img, (ax, y + 14), (sx(min(amb + 150, run.length)), y + 14), (120, 120, 120), 2)
            text(img, (sx(min(amb + 75, run.length)), y + 18), "150 m", 11, GREY, anchor="ma")
    text(img, (x0, y - 46), "Start", 12, GREY)
    text(img, (x1, y - 46), "Hospital", 12, GREY, anchor="ra")
    clock = (min(t, run.arrive) if run.arrive else t) - run.depart
    text(img, (PW - 12, 10), f"{max(clock, 0):.0f} s", 26, WHITE, bold=True, anchor="ra")
    stops = sum(1 for k in run.stops if k <= t)
    text(img, (PW - 12, 44), f"time stopped {stops} s", 13, GREY, anchor="ra")
    for k, line in enumerate(wrap(run.caption(t), 15, PW - 32)):
        text(img, (16, H - TOP - 62 + 22 * k), line, 15, WHITE)
    return img


def card(lines, extra=None):
    img = np.full((H, W, 3), BG, np.uint8)
    if extra is not None:
        extra(img)
    for xy, s, size, fill, bold in lines:
        text(img, xy, s, size, fill, bold)
    return img


def overview(net, roads, run, measured):
    """The whole net with the route, its 5 junctions and the lights with measured cycles."""
    xs, ys = run.route_xy[:, 0], run.route_xy[:, 1]
    cx, cy, half_w = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, (xs.max() - xs.min()) / 2 + 250
    box_h, box_w = 470, 760
    half_h = half_w * box_h / box_w
    view = (cx - half_w, cy - half_h, cx + half_w, cy + half_h)

    def draw(img):
        m = img[200:200 + box_h, 480:480 + box_w]
        roads.draw(m, view, scale=box_w / (2 * half_w) * 1.6)
        to_px = view_tf(view, m.shape)
        cv2.polylines(m, [to_px(run.route_xy)], False, ROUTE, 4, cv2.LINE_AA)
        for tls in measured:
            for e in net.getEdges():
                if e.getTLS() is not None and e.getTLS().getID() == tls:
                    cv2.drawMarker(m, tuple(to_px(np.array([e.getShape()[-1]]))[0]), (255, 120, 200),
                                   cv2.MARKER_DIAMOND, 16, 3, cv2.LINE_AA)
                    break
        for i, xy in enumerate(run.stop_xy):
            p = tuple(to_px(np.array([xy]))[0])
            cv2.circle(m, p, 11, SIG["G"], -1, cv2.LINE_AA)
            text(m, (p[0] + 12, p[1] - 22), f"J{i + 1}", 15, WHITE, bold=True)
        for xy, s, dx, anchor in ((run.route_xy[0], "Start", 10, "la"), (run.route_xy[-1], "Hua Chiew", -12, "ra")):
            p = tuple(to_px(np.array([xy]))[0])
            cv2.circle(m, p, 7, (255, 255, 255), -1, cv2.LINE_AA)
            text(m, (p[0] + dx, p[1] + 8), s, 15, WHITE, bold=True, anchor=anchor)
    return draw


def seed_spread(folder, level):
    out = []
    for n in sorted(folder.glob(f"naive_{level}_*_fixed")):
        p = folder / n.name.replace("naive_", "planner_fixed_", 1)
        if not re.fullmatch(rf"naive_{level}_\d+_fixed", n.name) or not (p / "metrics.json").exists():
            continue  # no incident, usual start only
        a = json.loads((n / "metrics.json").read_text())["amb_trip_s"] or 1500
        b = json.loads((p / "metrics.json").read_text())["amb_trip_s"] or 1500
        out.append(a - b)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--left", type=Path, required=True)
    ap.add_argument("--right", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--speed", type=float, default=10)
    ap.add_argument("--seeds", type=Path, help="run folder with the naive / planner_fixed pairs over seeds")
    a = ap.parse_args()
    cfg, net_path, _, _ = load(a.config)
    net = sumolib.net.readNet(str(net_path), withPrograms=True)
    roads = Roads(net)
    L, R = Run(a.left, net), Run(a.right, net)
    level, seed = L.metrics["run"].split("_")[1:3]
    measured = [t for s in (cfg.get("signals") or {}).values() for t in s["tls"]]

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           str(a.out)], stdin=subprocess.PIPE)

    def hold(img, seconds):
        for _ in range(int(seconds * FPS)):
            ff.stdin.write(img.tobytes())

    C = lambda x, y, s, size=20, fill=WHITE, bold=False: ((x, y), s, size, fill, bold)
    hold(card([C(80, 250, "How one planner experiment runs", 44, CYAN, True),
               C(80, 320, "The same simulated traffic, run twice: simple pre-emption vs RETINA's early greens", 22),
               C(80, 360, f"SUMO, Hua Chiew old town, measured signal cycles, {level} traffic, seed {seed}", 18, GREY),
               C(80, 392, "Simulation only: no real ambulance, no real signals were changed", 18, GREY)]), 5)
    hold(card([C(60, 40, "1  The setup", 34, CYAN, True),
               C(60, 100, "Road network: OpenStreetMap,", 18), C(60, 124, "3,596 roads, 38 traffic lights", 18),
               C(60, 168, "Signals: cycle lengths measured", 18), C(60, 192, "from BMA video at 3 junctions", 18),
               C(60, 216, "(pink); the rest SUMO's 90 s", 18, GREY),
               C(60, 260, f"Traffic ({level}): 600 veh/h along the", 18), C(60, 284, "route, 250 veh/h per lane across", 18),
               C(60, 308, "each junction, random trips around", 18), C(60, 332, "70 % cars, 26 % motorcycles", 18, GREY),
               C(60, 376, "Timeline: 600 s warm-up so queues", 18), C(60, 400, "form; ambulance leaves at 900 s;", 18),
               C(60, 424, "run ends at 2400 s", 18),
               C(60, 468, "Same seed = same traffic in both", 18, ORANGE, True),
               C(60, 492, "runs until they act differently", 18, ORANGE, True),
               C(60, 540, "Route: 2.5 km, 5 signal junctions", 18), C(60, 564, "(J1-J5), from Phan Phiphop bridge", 18),
               C(60, 588, "to Hua Chiew Hospital", 18)],
              overview(net, roads, L, measured)), 14)
    hold(card([C(80, 60, "2  The goal, written down before the runs", 34, CYAN, True),
               C(80, 140, "Ambulance: the planner must beat the strongest other method,", 22),
               C(80, 172, "with the 95 % bootstrap interval of the median saving above 0, in every condition", 22),
               C(80, 204, "(3 traffic levels x 3 incident types)", 22, GREY),
               C(80, 262, "Other traffic: at most +5 s extra delay per vehicle against no help", 22),
               C(80, 340, "3  What is compared", 34, CYAN, True),
               C(80, 410, "Simple pre-emption (like commercial systems)", 22, ORANGE, True),
               C(80, 442, "A light turns green once the ambulance is within 150 m, until it passes.", 20),
               C(80, 470, "The queue in front of it has only those few seconds to leave.", 20, GREY),
               C(80, 530, "RETINA planner", 22, CYAN, True),
               C(80, 562, "Every second it counts the queue at each junction ahead, works out how long that queue", 20),
               C(80, 590, "needs to leave, and starts the green that much before the ambulance is due.", 20),
               C(80, 618, "Both use the same route here, so only the signal control differs.", 20, GREY)]), 14)

    t, end = min(L.depart, R.depart) - 15, max(x.arrive or x.t1 for x in (L, R)) + 6
    cl = cr = None
    while t < end:
        frame = np.full((H, W, 3), BG, np.uint8)
        text(frame, (W // 2, 14), f"Same traffic, same route · {a.speed:.0f}x speed · stopped = orange, "
                                  "signals: green / red dots at the 5 junctions", 15, GREY, anchor="ma")
        for k, (run, title, rule) in enumerate(((L, "Simple pre-emption", "green when the ambulance is within 150 m"),
                                                (R, "RETINA planner", "green early, sized to each queue"))):
            row = run.row(t)
            amb = next(((v[1], v[2]) for v in row["veh"] if v[0] == "amb"), None)
            target = amb or (tuple(run.route_xy[-1]) if t > run.depart else tuple(run.route_xy[0]))
            prev = cl if k == 0 else cr
            c = target if prev is None else (prev[0] + 0.15 * (target[0] - prev[0]), prev[1] + 0.15 * (target[1] - prev[1]))
            if k == 0:
                cl = c
            else:
                cr = c
            frame[TOP:, k * (PW + 20):k * (PW + 20) + PW] = panel(run, roads, t, c, title, rule)
        ff.stdin.write(frame.tobytes())
        t += a.speed / FPS

    lines = [C(80, 60, "Result of this pair", 34, CYAN, True),
             C(80, 140, f"Simple pre-emption: {L.trip:.0f} s", 30, ORANGE, True),
             C(80, 186, f"RETINA planner: {R.trip:.0f} s", 30, CYAN, True),
             C(80, 236, f"{L.trip - R.trip:.0f} s faster in this pair, which was picked because its saving is close "
                        "to the median, not the best", 20, GREY)]
    if a.seeds:
        d = seed_spread(a.seeds, level)
        lines += [C(80, 320, f"Over {len(d)} seeds at {level} traffic, no incident:", 24, WHITE, True),
                  C(80, 362, f"planner faster in {sum(x > 0 for x in d)}, slower in {sum(x < 0 for x in d)}; "
                             f"median {statistics.median(d):g} s faster", 22),
                  C(80, 396, f"(range {min(d):.0f} to +{max(d):.0f} s; a trip that never arrives counts as 1500 s)",
                    18, GREY)]
    lines += [C(80, 480, "One pair is an illustration, not the result. The experiments judge the pass bars on",
                20, GREY),
              C(80, 508, "thousands of paired runs, with bootstrap intervals, over every traffic level and incident.",
                20, GREY),
              C(80, 560, "Simulation only. Traffic volumes are below the real counts.", 20, GREY)]
    hold(card(lines), 10)
    ff.stdin.close()
    ff.wait()
    print(a.out)


if __name__ == "__main__":
    main()
