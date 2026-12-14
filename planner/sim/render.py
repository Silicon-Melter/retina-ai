"""Offline demo video of one choosing-mode run (no GUI): the wave from the hospital, the top-3 routes, the ambulance.

    python -m sim.render --run data/wide/runs/planner_mid_0_inc_corridor --out data/wide/video/<run>.mp4 [--fps 20]

Reads explored.json, routes.json, trace.json, signals.json and metrics.json from the run folder (written by sim.run in
the planner modes) and draws 1280x720 frames with OpenCV and Pillow, piped to ffmpeg (H.264). Phase A: the wave grows
from the hospital; B: the three routes with ETAs and the incident; C: the ambulance at --speed x real time, signals
turning green when the planner serves them. The "without RETINA" figure is the trip of the `none` run with the same
level, seed and incident, if it exists next to this one. Also writes <out>.png, a still of phase B.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import sumolib
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

from planner.netcfg import ROOT, load
from sim.run import AMB_DEPART, CHOOSING

W, H = 1280, 720
TOP, BOTTOM, SIDE = 84, 24, 24  # the map area leaves a title band at the top
BG, ROAD = (23, 17, 13), (60, 50, 43)  # BGR
CHOSEN, ALT, RED, GREEN = (255, 229, 0), (170, 160, 150), (77, 72, 229), (88, 210, 48)
FONT_DIR = Path("/usr/share/fonts/truetype")
FONTS = {"latin": FONT_DIR / "dejavu/DejaVuSans.ttf", "latin_bold": FONT_DIR / "dejavu/DejaVuSans-Bold.ttf",
         "thai": FONT_DIR / "noto/NotoSansThai-Regular.ttf"}
_font_cache = {}


def font(size, bold=False, thai=False):
    key = ("thai" if thai else "latin_bold" if bold else "latin", size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(FONTS[key[0]]), size)
    return _font_cache[key]


def runs(text, size, bold):
    """[(piece, font)]: Thai and other characters are split, because each script has its own font file."""
    out = []
    for c in text:
        th = "\u0e00" <= c <= "\u0e7f"
        if out and out[-1][2] == th:
            out[-1][0] += c
        else:
            out.append([c, font(size, bold, th), th])
    return [(t, f) for t, f, _ in out]


class Map:
    """lat/lon -> pixels (equirectangular, fitted to the given points)."""

    def __init__(self, pts):
        pts = np.asarray(pts)
        (la0, lo0), (la1, lo1) = pts.min(0), pts.max(0)
        self.lat0 = (la0 + la1) / 2
        self.cos = np.cos(np.radians(self.lat0))
        wx, wy = (lo1 - lo0) * self.cos, la1 - la0
        self.k = min((W - 2 * SIDE) / wx, (H - TOP - BOTTOM) / wy)
        self.lon_c, self.lat_c = (lo0 + lo1) / 2, (la0 + la1) / 2
        self.cx, self.cy = W / 2, TOP + (H - TOP - BOTTOM) / 2

    def px(self, latlon):
        a = np.asarray(latlon, dtype=float).reshape(-1, 2)
        x = self.cx + (a[:, 1] - self.lon_c) * self.cos * self.k
        y = self.cy - (a[:, 0] - self.lat_c) * self.k
        return np.stack([x, y], 1)

    def poly(self, latlon):
        return np.round(self.px(latlon)).astype(np.int32).reshape(-1, 1, 2)


def road_layer(net, m):
    img = np.full((H, W, 3), BG, np.uint8)
    for e in net.getEdges():
        pts = [net.convertXY2LonLat(x, y)[::-1] for x, y in e.getShape()]
        cv2.polylines(img, [m.poly(pts)], False, ROAD, 1, cv2.LINE_AA)
    return img


def wave_colors(n=256):
    """BGR lookup, bright (near the hospital) to purple (far), perceptually uniform (viridis reversed)."""
    rgb = colormaps["viridis_r"](np.linspace(0, 0.88, n))[:, :3] * 255
    return rgb[:, ::-1].astype(np.uint8)


def draw_wave(img, m, edges, lut, t_max, upto):
    for e in edges:
        if e["t_s"] > upto:
            break
        c = tuple(int(v) for v in lut[min(int(e["t_s"] / t_max * 255), 255)])
        cv2.polylines(img, [m.poly(e["line"])], False, c, 2, cv2.LINE_AA)


def draw_route(img, m, line, color, width):
    p = m.poly(line)
    cv2.polylines(img, [p], False, (0, 0, 0), width + 4, cv2.LINE_AA)
    cv2.polylines(img, [p], False, color, width, cv2.LINE_AA)


def draw_markers(img, m, start, hospital, incident):
    for latlon, col in ((start, GREEN), (hospital, (255, 255, 255))):
        x, y = m.px(latlon)[0].round().astype(int)
        cv2.circle(img, (x, y), 11, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 9, col, -1, cv2.LINE_AA)
    x, y = m.px(hospital)[0].round().astype(int)
    cv2.line(img, (x - 5, y), (x + 5, y), RED, 3)
    cv2.line(img, (x, y - 5), (x, y + 5), RED, 3)
    if incident:
        x, y = m.px(incident)[0].round().astype(int)
        for s in ((1, 1), (1, -1)):
            cv2.line(img, (x - 10 * s[0], y - 10 * s[1]), (x + 10 * s[0], y + 10 * s[1]), (0, 0, 0), 9, cv2.LINE_AA)
            cv2.line(img, (x - 10 * s[0], y - 10 * s[1]), (x + 10 * s[0], y + 10 * s[1]), RED, 5, cv2.LINE_AA)


def pill(d, xy, text, size=18, bold=True, fg=(255, 255, 255), bg=(20, 24, 30, 215), anchor="la"):
    """Text in a dark rounded box. anchor: l/m/r then a (top) or m (middle) of the box at xy; mixed Thai/Latin works."""
    parts = runs(text, size, bold)
    w = sum(f.getlength(t) for t, f in parts)
    h = size * 1.25
    x = xy[0] - {"l": 0, "m": w / 2, "r": w}[anchor[0]]
    cy = xy[1] + (h / 2 if anchor[1] == "a" else 0)
    d.rounded_rectangle((x - 7, cy - h / 2 - 3, x + w + 7, cy + h / 2 + 3), 6, fill=bg)
    for t, f in parts:
        d.text((x, cy), t, font=f, fill=fg, anchor="lm")
        x += f.getlength(t)


def label_point(line_px, away_from):
    """The point of a polyline (pixels) farthest from the other polyline's points, for a label that doesn't overlap it."""
    cand = line_px[np.linspace(len(line_px) * 0.15, len(line_px) * 0.85, 25).astype(int)]
    if away_from is None:
        return cand[len(cand) // 2]
    d = np.linalg.norm(cand[:, None] - away_from[None], axis=2).min(1)
    return cand[int(d.argmax())]


def legend(img, t_max, lut):
    x0, y0, w = 40, H - 56, 240
    for i in range(w):
        cv2.line(img, (x0 + i, y0), (x0 + i, y0 + 10), tuple(int(v) for v in lut[int(i / (w - 1) * 255)]), 1)
    return x0, y0, w


def text_pass(img, items):
    """items: list of (fn(draw)); draws all text on one PIL conversion."""
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    for fn in items:
        fn(d)
    return cv2.cvtColor(np.array(Image.alpha_composite(im, over).convert("RGB")), cv2.COLOR_RGB2BGR)


def header(title, sub):
    def fn(d):
        d.rectangle((0, 0, W, 70), fill=(13, 17, 23, 235))
        d.text((24, 8), title, font=font(30, True), fill=(255, 255, 255))
        d.text((24, 44), sub, font=font(16), fill=(170, 180, 192))
    return fn


def legend_text(x0, y0, w, t_max):
    def fn(d):
        f = font(14)
        d.text((x0, y0 - 22), "seconds to Hua Chiew", font=font(14, True), fill=(220, 225, 232))
        d.text((x0, y0 + 14), "0", font=f, fill=(200, 205, 212))
        d.text((x0 + w, y0 + 14), f"{t_max:.0f} s", font=f, fill=(200, 205, 212), anchor="ra")
    return fn


def mmss(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


class Video:
    def __init__(self, out, fps):
        out.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20",
                                   "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                                  stdin=subprocess.PIPE)
        self.n = 0

    def add(self, frame):
        self.p.stdin.write(frame.tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def find_without(run):
    """amb_trip_s of the `none` run with the same level, seed and incident, or None."""
    for mode in sorted(CHOOSING, key=len, reverse=True):
        if run.name.startswith(mode + "_"):
            f = run.parent / ("none_" + run.name[len(mode) + 1:]) / "metrics.json"
            return json.loads(f.read_text()).get("amb_trip_s") if f.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew_wide.yaml")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--speed", type=float, default=10, help="phase C speed-up over real time")
    ap.add_argument("--wave-s", type=float, default=6)
    ap.add_argument("--routes-s", type=float, default=3)
    args = ap.parse_args()

    run = args.run
    ex, routes, trace, signals, metrics = (json.loads((run / f).read_text())
                                           for f in ("explored.json", "routes.json", "trace.json", "signals.json",
                                                     "metrics.json"))
    without = find_without(run)
    net = sumolib.net.readNet(str(load(args.config)[1]))
    chosen, alts = routes["chosen"], routes["alternatives"]
    incident = (routes["incidents"][0]["lat"], routes["incidents"][0]["lon"]) if routes["incidents"] else None
    start, hospital = chosen["polyline"][0], chosen["polyline"][-1]
    pts = [p for e in ex["edges"] for p in e["line"]] + [p for r in [chosen, *alts] for p in r["polyline"]]
    m = Map(pts)
    base = road_layer(net, m)
    lut, t_max = wave_colors(), ex["t_max_s"]
    edges = ex["edges"]
    full = base.copy()
    draw_wave(full, m, edges, lut, t_max, t_max)
    leg = (40, H - 56, 240)  # legend bar position; legend() draws it on the frames that show the wave

    fps = args.fps
    vid = Video(args.out, fps)
    ptx = lambda r: m.poly(r["polyline"]).reshape(-1, 2)
    chosen_px = ptx(chosen)
    inc_px = m.px(incident) if incident else chosen_px[:1]
    hit = set(metrics.get("incident", {}).get("edges", [])) & set(metrics["route"]["edges"])

    # phase A: the wave grows from the hospital
    layer = base.copy()
    na = int(args.wave_s * fps)
    drawn = 0
    for i in range(na):
        upto = t_max * (i + 1) / na
        while drawn < len(edges) and edges[drawn]["t_s"] <= upto:
            draw_wave(layer, m, [edges[drawn]], lut, t_max, t_max)
            drawn += 1
        f = layer.copy()
        legend(f, t_max, lut)
        draw_markers(f, m, start, hospital, None)
        f = text_pass(f, [header("RETINA planner: travel-time wave",
                                 "Search outward from Hua Chiew Hospital over live travel times; each road is coloured by "
                                 "seconds to the hospital"),
                          legend_text(*leg, t_max),
                          lambda d, u=upto: pill(d, (W - 24, H - 40), f"wave reaches {u:.0f} s", anchor="ra")])
        vid.add(f)

    # phase B: the three routes
    dim = cv2.addWeighted(base, 0.6, full, 0.4, 0)
    f = dim.copy()
    for r in reversed(alts):
        draw_route(f, m, r["polyline"], ALT, 5)
    draw_route(f, m, chosen["polyline"], CHOSEN, 8)
    draw_markers(f, m, start, hospital, incident)
    legend(f, t_max, lut)
    labels = []
    for r, col, main in [(chosen, CHOSEN, True)] + [(a, ALT, False) for a in alts]:
        px = ptx(r)
        x, y = label_point(px, None if main else np.vstack([chosen_px, inc_px]))
        text = (f"RETINA route: {r['eta_s']} s" if main else f"{r['eta_s']} s") + f"  {r['distance_m'] / 1000:.1f} km"
        labels.append(lambda d, x=x, y=y, t=text, v=r["via"], main=main: (
            pill(d, (x, y - 30), t, 20 if main else 17, fg=(0, 229, 255) if main else (210, 215, 222), anchor="mm"),
            pill(d, (x, y - 6), "via " + v, 15, False, fg=(225, 230, 236), anchor="mm")))
    hx, hy = m.px(hospital)[0]
    sx, sy = m.px(start)[0]
    sub = ("Ranked by predicted arrival with early greens on each route" if not incident else
           "Incident on the direct road: the chosen route still passes it" if hit else
           "Incident on the direct road: the planner picks a route that avoids it")
    labels += [lambda d: pill(d, (hx + 18, hy), "Hua Chiew Hospital", 17, anchor="lm"),
               lambda d: pill(d, (sx - 14, sy + 12), "Start: Phan Phiphop bridge", 17, anchor="ra")]
    if incident:
        ix, iy = m.px(incident)[0]
        labels.append(lambda d: pill(d, (ix, iy + 26), "incident", 17, fg=(255, 120, 120), anchor="mm"))
    still = text_pass(f, [header("Top 3 routes", sub), legend_text(*leg, t_max), *labels])
    cv2.imwrite(str(args.out.with_suffix(".png")), still)
    for _ in range(int(args.routes_s * fps)):
        vid.add(still)

    # phase C: the ambulance
    ts = np.array([r["t"] for r in trace], float)
    ll = np.array([[r["lat"], r["lon"]] for r in trace])
    t0, t1 = ts[0], ts[-1]
    nc = int((t1 - t0) / args.speed * fps) + 1
    cbase = cv2.addWeighted(base, 0.85, full, 0.15, 0)
    draw_route(cbase, m, chosen["polyline"], (150, 120, 20), 5)
    draw_markers(cbase, m, start, hospital, incident)
    sig = [(m.px([s["lat"], s["lon"]])[0].round().astype(int), s) for s in signals]
    trail = cbase.copy()
    prev = None
    eta_txt = f"ETA {chosen['eta_s']} s" + (f"  (vs {without:.0f} s without RETINA)" if without else "")
    for k in range(nc + int(2 * fps)):
        t = min(t0 + k * args.speed / fps, t1)
        pos = m.px([np.interp(t, ts, ll[:, 0]), np.interp(t, ts, ll[:, 1])])[0]
        xy = tuple(int(v) for v in pos.round())
        if prev is not None:
            cv2.line(trail, prev, xy, RED, 4, cv2.LINE_AA)
        prev = xy
        f = trail.copy()
        for (x, y), s in sig:
            g, r = s["green_t"], s["restore_t"]
            active = g is not None and t >= g and (r is None or t < r)
            cleared = r is not None and t >= r  # given its green and handed back: a green ring
            cv2.circle(f, (int(x), int(y)), 11, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(f, (int(x), int(y)), 8, GREEN if active or cleared else RED, 2 if cleared else -1, cv2.LINE_AA)
            if active:
                cv2.circle(f, (int(x), int(y)), 17, GREEN, 2, cv2.LINE_AA)
        cv2.circle(f, xy, 13, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(f, xy, 10, RED, -1, cv2.LINE_AA)
        done = t >= t1
        trip = metrics["amb_trip_s"]
        line = (f"Arrived in {trip:.0f} s" + (f"  (vs {without:.0f} s without RETINA, "
                                              f"{100 * (1 - trip / without):.0f}% faster)" if without else "")
                if done and trip else eta_txt)
        n_green = sum(1 for _, s in sig if s["green_t"] is not None and t >= s["green_t"])
        f = text_pass(f, [header("The ambulance with early greens",
                                 f"{args.speed:g}x real time; green = early green from the planner (ring = done), "
                                 "red = fixed program"),
                          lambda d, t=t, line=line, n=n_green: (
                              pill(d, (W - 24, H - 40), f"{mmss(t - AMB_DEPART)}   {line}", 22, anchor="ra"),
                              pill(d, (24, H - 40), f"greens given: {n} of {len(sig)}", 17, anchor="la"))])
        vid.add(f)
    vid.close()
    print(f"{vid.n} frames, {vid.n / fps:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
