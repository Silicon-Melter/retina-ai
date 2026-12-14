"""Satellite and SUMO maps of the ambulance camera groups (../perception/docs/camera_groups.yaml).

Per group <g>:
  data/groups/<g>_sat.png                       Esri imagery, route, start A, hospital H, numbered cameras, legend
  sumo/groups/<g>/<g>.osm.xml, .net.xml         OSM (route bbox + 250 m) -> netconvert (lefthand)
  sumo/groups/<g>/<g>.poi.xml, .sumocfg         camera/start/hospital POIs + route polyline; sumo-gui -c <g>.sumocfg
  data/groups/<g>_sumo.png                      SUMO lanes with the same overlay and legend
--group all also writes data/groups/all_groups_sat.png and docs/groups.md.
Downloads are cached (data/sat/<g>.png, sumo/groups/<g>/<g>.osm.xml); --refetch downloads them again.

Needs ../perception/data/cameras/all.csv (BMA's camera list, for the English names), which is not included in this
repo: without it the script stops at import. The committed sumo/groups/ nets and docs/groups.md are its outputs.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sumolib  # noqa: E402
import yaml  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from fetch_osm import build_net, download  # noqa: E402
from fetch_sat import fetch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cam2map.geo import latlon_to_px  # noqa: E402

PERC = ROOT.parent / "perception"
GROUPS = yaml.safe_load(open(PERC / "docs/camera_groups.yaml"))
ROUTES = {f["properties"]["group"]: f["geometry"]["coordinates"]  # [[lon, lat], ...]
          for f in json.load(open(PERC / "docs/camera_groups.geojson"))["features"]
          if f["geometry"]["type"] == "LineString"}
BMA = {int(r["id"]): r for r in csv.DictReader(open(PERC / "data/cameras/all.csv"))}
EN_MISMATCH = {1039, 100, 432, 109}  # BMA's English name names another place than its Thai name

COLOR = {"recording": "#e3262f", "ready": "#f59f00"}  # route and camera colour by status
SUMO_COLOR = {"recording": "227,38,47", "ready": "245,159,0"}
ON_COLOR = {"recording": "white", "ready": "black"}
START_C, HOSP_C = "#1d3fbf", "#1a9641"
plt.rcParams["font.family"] = ["Noto Sans", "Noto Sans Thai"]  # Noto Sans Thai has no Latin glyphs
FONT = "Noto Sans + Noto Sans Thai"
MAX_PX = 4000  # long side of a map panel
TITLE_H, PAD = 136, 28
R_CIRC, F_NUM, F_LAB, F_LEG = 20, 22, 24, 25  # px (dpi 72: 1 pt = 1 px)
RND = plt.figure(dpi=72).canvas.get_renderer()


def tsize(s, size, bold=False):
    w, h, d = RND.get_text_width_height_descent(s, FontProperties(size=size, weight="bold" if bold else "normal"),
                                                 ismath=False)
    return w, h


def wrap(s, size, width):
    """Greedy word wrap on spaces to a pixel width (a long unspaced Thai run stays on one line)."""
    lines, cur = [], ""
    for word in s.split():
        t = f"{cur} {word}".strip()
        if cur and tsize(t, size)[0] > width:
            lines.append(cur)
            cur = word
        else:
            cur = t
    return lines + [cur] if cur else [""]


def box(lats, lons, margin_m):
    """(s, w, n, e) around the points plus margin_m."""
    dlat = margin_m / 111320
    dlon = margin_m / (111320 * math.cos(math.radians(np.mean(lats))))
    return min(lats) - dlat, min(lons) - dlon, max(lats) + dlat, max(lons) + dlon


def group_box(g, margin_m):
    r = ROUTES[g["group"]]
    return box([p[1] for p in r] + [c["lat"] for c in g["cameras"]] + [g["hospital_latlon"][0]],
               [p[0] for p in r] + [c["lon"] for c in g["cameras"]] + [g["hospital_latlon"][1]], margin_m)


def merc_frame(bx, zoom):
    """Global Web-Mercator px box (x0, y0, x1, y1) of bx and the scale k that fits it in MAX_PX."""
    s, w, n, e = bx
    x0, y0 = (int(v) for v in latlon_to_px(zoom, n, w))
    x1, y1 = (int(v) for v in latlon_to_px(zoom, s, e))
    return x0, y0, x1, y1, min(1.0, MAX_PX / max(x1 - x0, y1 - y0))


def frame(bx, zoom):
    """Map panel for bx at zoom: size Wd x Hd, P(lats, lons) -> panel px (Web Mercator), and px per metre."""
    x0, y0, x1, y1, k = merc_frame(bx, zoom)
    m_per_px = 2 * math.pi * 6378137.0 * math.cos(math.radians((bx[0] + bx[2]) / 2)) / (256 * 2**zoom)

    def P(lat, lon):
        x, y = latlon_to_px(zoom, np.asarray(lat, float), np.asarray(lon, float))
        return (x - x0) * k, (y - y0) * k
    return round((x1 - x0) * k), round((y1 - y0) * k), P, k / m_per_px


def imagery(name, bx, zoom, refetch):
    out = ROOT / "data/sat" / name
    x0, y0, x1, y1, _ = merc_frame(bx, zoom)
    if not refetch and out.with_suffix(".png").exists():
        meta = json.loads(out.with_suffix(".json").read_text())
        if (meta["zoom"], meta["x0"], meta["y0"], meta["width"], meta["height"]) == (zoom, x0, y0, x1 - x0, y1 - y0):
            return cv2.imread(str(out.with_suffix(".png"))), meta
    print(f"esri: {name} zoom {zoom}, {x1 - x0}x{y1 - y0} px")
    return fetch(zoom, x0, y0, x1, y1, out)


# ---------------------------------------------------------------- overlay: markers, labels, leader lines

def route_samples(xy, step=3.0):
    pts = [xy[0]]
    for a, b in zip(xy[:-1], xy[1:]):
        n = max(1, int(np.hypot(*(b - a)) / step))
        pts += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.array(pts)


def overlaps(b, boxes):
    return any(b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3] for o in boxes)


def place(items, route_pts, W, H, keepout):
    """Give each item a circle centre (cx, cy) and a label box (lx, ly, w, h) without overlaps.

    items: dicts with anchor x, y, circle radius r and label w, h, in output px. Circles stay on their anchor
    unless that collides with an earlier circle; labels go next to their circle, further out (with a leader
    line) only when every nearby spot is taken. Among free spots the one covering the least route wins."""
    def hits(b):
        return int(((route_pts[:, 0] > b[0]) & (route_pts[:, 0] < b[2]) &
                    (route_pts[:, 1] > b[1]) & (route_pts[:, 1] < b[3])).sum())

    def inside(b):
        return b[0] > 4 and b[1] > 4 and b[2] < W - 4 and b[3] < H - 4

    circles = []
    for it in items:
        r = it["r"]
        cand = [(it["x"], it["y"])] + [(it["x"] + d * math.cos(a), it["y"] + d * math.sin(a))
                                       for d in (2.4 * r + 4, 3.6 * r + 6, 5 * r + 8, 7 * r + 10)
                                       for a in np.radians(np.arange(0, 360, 30))]
        best = None
        for i, (cx, cy) in enumerate(cand):
            b = (cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3)
            if overlaps(b, circles) or not inside(b):
                continue
            score = (0 if i == 0 else 1 + (i - 1) // 12, hits(b) if i else 0)
            if best is None or score < best[0]:
                best = (score, cx, cy)
            if i == 0:
                break
        _, it["cx"], it["cy"] = best or (None, it["x"], it["y"])
        circles.append((it["cx"] - r - 2, it["cy"] - r - 2, it["cx"] + r + 2, it["cy"] + r + 2))
    anchors = [(it["x"] - 6, it["y"] - 6, it["x"] + 6, it["y"] + 6) for it in items]
    labels = []
    for it in items:
        cx, cy, r, w, h = it["cx"], it["cy"], it["r"], it["w"], it["h"]
        best = None
        for ring, gap in enumerate((5, 26, 55, 95, 150)):
            d, q = r + gap, (r + gap) * 0.72
            for lx, ly in ((cx + d, cy - h / 2), (cx - d - w, cy - h / 2), (cx - w / 2, cy - d - h),
                           (cx - w / 2, cy + d), (cx + q, cy - q - h), (cx - q - w, cy - q - h),
                           (cx + q, cy + q), (cx - q - w, cy + q)):
                b = (lx, ly, lx + w, ly + h)
                if not inside(b) or overlaps(b, circles + anchors + labels + keepout):
                    continue
                score = (ring, hits(b))
                if best is None or score < best[0]:
                    best = (score, lx, ly)
            if best is not None:
                break
        if best is None:  # nowhere free: put it to the right anyway
            best = (None, cx + r + 5, cy - h / 2)
        _, it["lx"], it["ly"] = best
        labels.append((it["lx"] - 2, it["ly"] - 2, it["lx"] + w + 2, it["ly"] + h + 2))


def halo(w):
    return [pe.Stroke(linewidth=w, foreground="black"), pe.Normal()]


def draw_route(ax, xy, color, lw=6):
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=5,
            path_effects=halo(lw + 3))
    # direction of travel: a triangle every ~fifth of the route
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    for f in (0.1, 0.3, 0.5, 0.7, 0.9):
        p = np.array([np.interp(f * cum[-1], cum, xy[:, j]) for j in (0, 1)])
        q = np.array([np.interp(f * cum[-1] + 8, cum, xy[:, j]) for j in (0, 1)])
        ang = math.degrees(math.atan2(-(q - p)[1], (q - p)[0]))  # screen y is down
        ax.plot(*p, marker=(3, 0, ang - 90), ms=lw * 4, mfc="white", mec="black", mew=1.5, zorder=6)


def overlay(ax, g, P, W, H, keepout):
    """Route, A, H and numbered camera markers; P(lats, lons) -> (xs, ys) in output px."""
    color, on = COLOR[g["status"]], ON_COLOR[g["status"]]
    r = np.array(ROUTES[g["group"]])
    xy = np.stack(P(r[:, 1], r[:, 0]), axis=1)
    draw_route(ax, xy, color)
    items = [dict(x=xy[0, 0], y=xy[0, 1], text="A", label="A · start", fc=START_C, on="white")]
    hx, hy = P(np.array([g["hospital_latlon"][0]]), np.array([g["hospital_latlon"][1]]))
    items.append(dict(x=hx[0], y=hy[0], text="H", label=f"H · {g['hospital']}", fc=HOSP_C, on="white"))
    cx, cy = P(np.array([c["lat"] for c in g["cameras"]]), np.array([c["lon"] for c in g["cameras"]]))
    for n, (c, x, y) in enumerate(zip(g["cameras"], cx, cy), 1):
        items.append(dict(x=x, y=y, text=str(n), label=f"{n} · {c['id']}", fc=color, on=on))
    draw_items(ax, items, route_samples(xy), W, H, keepout)


def draw_items(ax, items, route_pts, W, H, keepout, r=R_CIRC):
    for it in items:
        it.setdefault("r", r)
        w, h = tsize(it["label"], F_LAB, bold=True)
        it["w"], it["h"] = w + 14, h + 10
    place(items, route_pts, W, H, keepout)
    for it in items:
        x, y, cx, cy = it["x"], it["y"], it["cx"], it["cy"]
        if math.hypot(cx - x, cy - y) > 1:  # displaced circle: leader + true-position dot
            ax.plot([x, cx], [y, cy], color="white", lw=2.2, zorder=7, path_effects=halo(4.2))
            ax.add_patch(Circle((x, y), 5, fc=it["fc"], ec="black", lw=1.5, zorder=8))
        lx, ly, w, h = it["lx"], it["ly"], it["w"], it["h"]
        px, py = min(max(cx, lx), lx + w), min(max(cy, ly), ly + h)  # nearest point of the label box
        if math.hypot(px - cx, py - cy) > it["r"] + 12:
            ax.plot([cx, px], [cy, py], color="black", lw=1.5, zorder=7)
        if it["r"] >= 10:
            ax.add_patch(Circle((cx, cy), it["r"], fc=it["fc"], ec="black", lw=2, zorder=9))
            ax.text(cx, cy, it["text"], ha="center", va="center_baseline", fontsize=F_NUM if len(it["text"]) < 2
                    else F_NUM - 3, weight="bold", color=it["on"], zorder=10)
        else:
            ax.add_patch(Circle((cx, cy), it["r"], fc=it["fc"], ec="black", lw=1.5, zorder=9))
        ax.text(lx + w / 2, ly + h / 2, it["label"], ha="center", va="center", fontsize=F_LAB, weight="bold",
                zorder=11, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#333333", lw=1, alpha=0.93))


def furniture(ax, W, H, px_per_m, credit):
    """Scale bar + north arrow (bottom left) and credit (bottom right). Returns their keep-out boxes."""
    m = next(v for v in (2000, 1000, 500, 200, 100, 50) if v * px_per_m <= 0.18 * W)
    L, x0, y0 = m * px_per_m, 30, H - 34
    ax.add_patch(plt.Rectangle((x0 - 12, y0 - 52), L + 120, 74, fc="white", ec="#333333", alpha=0.9, zorder=12))
    ax.plot([x0, x0 + L], [y0, y0], color="black", lw=7, solid_capstyle="butt", zorder=13)
    ax.plot([x0, x0 + L / 2], [y0, y0], color="white", lw=4, solid_capstyle="butt", zorder=14)
    ax.text(x0 + L / 2, y0 - 12, f"{m:,} m", ha="center", va="bottom", fontsize=F_LAB, weight="bold", zorder=14)
    ax.annotate("N", xy=(x0 + L + 70, y0 - 42), xytext=(x0 + L + 70, y0 + 8), ha="center", va="bottom",
                fontsize=F_LAB, weight="bold", zorder=14, arrowprops=dict(arrowstyle="-|>", color="black", lw=2.5))
    cw, ch = tsize(credit, 20)
    ax.text(W - 14, H - 12, credit, ha="right", va="bottom", fontsize=20, zorder=14,
            bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="none", alpha=0.85))
    return [(x0 - 14, y0 - 56, x0 + L + 112, H), (W - cw - 30, H - ch - 30, W, H)]


# ---------------------------------------------------------------- figure: title, map panel, legend

def cam_rows(g):
    rows = []
    for n, c in enumerate(g["cameras"], 1):
        en = BMA.get(c["id"], {}).get("name_en", "").strip()
        rows.append((n, c, en + (" †" if en and c["id"] in EN_MISMATCH else "")))
    return rows


def legend(g):
    """-> f(width) -> (height, draw(ax)) for the camera table and the A/H key."""
    color, on = COLOR[g["status"]], ON_COLOR[g["status"]]
    rows = cam_rows(g)

    def make(width):
        cols = [60, 100, None, None, 170]  # #, id, Thai, English, m
        flex = (width - sum(c for c in cols if c)) / 2
        cols = [c or flex for c in cols]
        xs = np.concatenate([[0], np.cumsum(cols)])
        lh = F_LEG * 1.45
        body = []
        for n, c, en in rows:
            th = wrap(c["name_th"], F_LEG, cols[2] - 20)
            enl = wrap(en, F_LEG, cols[3] - 20) if en else ["–"]
            body.append((n, c, th, enl, max(len(th), len(enl)) * lh + 10))
        notes = [f"A  start: {g['start']}", f"H  {g['hospital']} · {g['hospital_th']}", f"via: {g['via']}"]
        if any(en.endswith("†") for _, _, en in rows):
            notes.append("† BMA's English name names a different place than its Thai name (as listed by BMA).")
        notes = [ln for s in notes for ln in wrap(s, F_LEG, width - 20)]
        height = lh + 12 + sum(b[4] for b in body) + 14 + len(notes) * lh

        def draw(ax):
            y = 0
            for x, t in zip(xs, ["#", "id", "Thai name (BMA)", "English name (BMA)"]):
                ax.text(x + 6, y + F_LEG * 1.05, t, va="baseline", fontsize=F_LEG, weight="bold")
            ax.text(xs[5] - 6, y + F_LEG * 1.05, "m from start", ha="right", va="baseline", fontsize=F_LEG,
                    weight="bold")
            y += lh + 4
            ax.plot([0, width], [y, y], color="#333333", lw=1.5)
            y += 8
            for i, (n, c, th, enl, rh) in enumerate(body):
                if i % 2 == 0:
                    ax.add_patch(plt.Rectangle((0, y - 4), width, rh, fc="#f0f0f0", ec="none", zorder=0))
                base = y + F_LEG * 1.05
                ax.add_patch(Circle((xs[0] + 22, base - F_LEG * 0.36), 15, fc=color, ec="black", lw=1.5))
                ax.text(xs[0] + 22, base - F_LEG * 0.36, str(n), ha="center", va="center_baseline",
                        fontsize=F_LEG - 6, weight="bold", color=on)
                ax.text(xs[1] + 6, base, str(c["id"]), va="baseline", fontsize=F_LEG, weight="bold")
                for j, ln in enumerate(th):
                    ax.text(xs[2] + 6, base + j * lh, ln, va="baseline", fontsize=F_LEG)
                for j, ln in enumerate(enl):
                    ax.text(xs[3] + 6, base + j * lh, ln, va="baseline", fontsize=F_LEG,
                            color="#222222" if enl != ["–"] else "#999999")
                ax.text(xs[5] - 6, base, f"{c['m_along']:,}", ha="right", va="baseline", fontsize=F_LEG)
                y += rh
            y += 14
            for ln in notes:
                ax.text(6, y + F_LEG * 1.05, ln, va="baseline", fontsize=F_LEG, color="#222222")
                y += lh
        return height, draw
    return make


def figure(Wd, Hd, title, subtitle, legend_fn, beside_w=1500):
    """Title band on top, map panel (Wd x Hd) below it, legend beside (tall maps) or below. -> fig, map ax."""
    if Hd > Wd:
        lh, draw = legend_fn(beside_w - 2 * PAD)
        Wt, Ht = Wd + beside_w, TITLE_H + max(Hd, lh + 2 * PAD)
        leg = (Wd + PAD, TITLE_H + PAD, beside_w - 2 * PAD, lh)
    else:
        lh, draw = legend_fn(Wd - 2 * PAD)
        Wt, Ht = Wd, TITLE_H + Hd + lh + 2 * PAD
        leg = (PAD, TITLE_H + Hd + PAD, Wd - 2 * PAD, lh)
    fig = plt.figure(figsize=(Wt / 72, Ht / 72), dpi=72, facecolor="white")

    def axes(x, y, w, h):  # px rect from the top left; data units = px, y down
        ax = fig.add_axes((x / Wt, 1 - (y + h) / Ht, w / Wt, h / Ht))
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.axis("off")
        return ax
    t = axes(0, 0, Wt, TITLE_H)
    t.text(PAD, 58, title, va="baseline", fontsize=40, weight="bold")
    t.text(PAD, 108, subtitle, va="baseline", fontsize=28, color="#222222")
    draw(axes(*leg))
    return fig, axes(0, TITLE_H, Wd, Hd)


def titles(g):
    n = len(g["cameras"])
    return (f"{g['group']}: route to {g['hospital']} ({g['hospital_th']})",
            f"{g['length_m']:,} m · {n} cameras · largest gap {g['max_gap_m']} m · status: {g['status']}"
            f"  ({'recorded' if g['status'] == 'recording' else 'reviewed, not recorded'})")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=72, facecolor="white")
    plt.close(fig)
    print(path.relative_to(ROOT))


# ---------------------------------------------------------------- satellite

def sat_map(g, refetch, zoom=18):
    bx = group_box(g, 150)
    img, _ = imagery(g["group"], bx, zoom, refetch)
    Wd, Hd, P, ppm = frame(bx, zoom)
    img = cv2.cvtColor(cv2.resize(img, (Wd, Hd), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    fig, ax = figure(Wd, Hd, *titles(g), legend(g))
    ax.imshow(img, extent=(0, Wd, Hd, 0), aspect="auto", zorder=0)
    ax.set_xlim(0, Wd)
    ax.set_ylim(Hd, 0)
    keep = furniture(ax, Wd, Hd, ppm,
                     "Imagery © Esri (World Imagery: Esri, Maxar, Earthstar Geographics, GIS User Community)")
    overlay(ax, g, P, Wd, Hd, keep)
    save(fig, ROOT / f"data/groups/{g['group']}_sat.png")


def overview(refetch, zoom=16):
    r_all = [p for g in GROUPS for p in ROUTES[g["group"]]]
    bx = box([p[1] for p in r_all] + [g["hospital_latlon"][0] for g in GROUPS],
             [p[0] for p in r_all] + [g["hospital_latlon"][1] for g in GROUPS], 400)
    img, _ = imagery("all_groups", bx, zoom, refetch)
    Wd, Hd, P, ppm = frame(bx, zoom)
    img = cv2.cvtColor(cv2.resize(img, (Wd, Hd), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    def leg(width):
        lh = F_LEG * 1.5
        lines = []
        for g in GROUPS:
            lines.append((g, [f"{g['group']}", f"{g['hospital']} · {g['hospital_th']}",
                              f"{g['length_m']:,} m · {len(g['cameras'])} cameras · largest gap {g['max_gap_m']} m",
                              f"status: {g['status']}"]))
        foot = wrap("Numbers in the per-group maps (data/groups/<group>_sat.png) follow route order. "
                    "A route starts at its free end and ends at H.", F_LEG, width - 10)
        height = len(lines) * (4 * lh + 24) + 3 * lh + len(foot) * lh

        def draw(ax):
            y = 0
            for st in COLOR:
                ax.plot([0, 50], [y + lh / 2, y + lh / 2], color=COLOR[st], lw=7, path_effects=halo(10))
                ax.text(64, y, {"recording": "recorded", "ready": "ready (reviewed, not recorded)"}[st],
                        va="top", fontsize=F_LEG, weight="bold")
                y += lh
            ax.add_patch(Circle((25, y + lh / 2), 13, fc=HOSP_C, ec="black", lw=1.5))
            ax.text(25, y + lh / 2, "H", ha="center", va="center_baseline", fontsize=F_LEG - 4, weight="bold",
                    color="white")
            ax.text(64, y, "hospital", va="top", fontsize=F_LEG, weight="bold")
            y += lh + 24
            for g, ls in lines:
                ax.add_patch(plt.Rectangle((0, y - 6), width, 4 * lh + 12, fc="#f0f0f0", ec="none", zorder=0))
                ax.plot([8, 8], [y, y + 4 * lh], color=COLOR[g["status"]], lw=8)
                for i, s in enumerate(ls):
                    ax.text(26, y + i * lh, s, va="top", fontsize=F_LEG + (4 if i == 0 else 0),
                            weight="bold" if i == 0 else "normal")
                y += 4 * lh + 24
            for ln in foot:
                ax.text(4, y, ln, va="top", fontsize=F_LEG, color="#333333")
                y += lh
        return height, draw
    n_cam = sum(len(g["cameras"]) for g in GROUPS)
    rec = [g["group"] for g in GROUPS if g["status"] == "recording"]
    fig, ax = figure(Wd, Hd, f"Ambulance camera groups: {len(GROUPS)} routes, {n_cam} cameras",
                     f"recorded: {', '.join(rec)}", leg, beside_w=1100)
    ax.imshow(img, extent=(0, Wd, Hd, 0), aspect="auto", zorder=0)
    ax.set_xlim(0, Wd)
    ax.set_ylim(Hd, 0)
    keep = furniture(ax, Wd, Hd, ppm, "Imagery © Esri (World Imagery)")
    items, pts = [], []
    for g in GROUPS:
        r = np.array(ROUTES[g["group"]])
        xy = np.stack(P(r[:, 1], r[:, 0]), axis=1)
        draw_route(ax, xy, COLOR[g["status"]], lw=5)
        pts.append(route_samples(xy))
        cx, cy = P(np.array([c["lat"] for c in g["cameras"]]), np.array([c["lon"] for c in g["cameras"]]))
        ax.scatter(cx, cy, s=130, c="white", edgecolors="black", linewidths=1.5, zorder=8)
        hx, hy = P(np.array([g["hospital_latlon"][0]]), np.array([g["hospital_latlon"][1]]))
        items.append(dict(x=hx[0], y=hy[0], text="H", label=f"H · {g['hospital']}", fc=HOSP_C, on="white"))
        mid = xy[len(xy) // 3]
        items.append(dict(x=mid[0], y=mid[1], r=3, text="", label=f"{g['group']} ({len(g['cameras'])} cams)",
                          fc=COLOR[g["status"]], on="black"))
    draw_items(ax, items, np.concatenate(pts), Wd, Hd, keep, r=15)
    save(fig, ROOT / "data/groups/all_groups_sat.png")


# ---------------------------------------------------------------- SUMO

def sumo_files(g, refetch):
    name = g["group"]
    d = ROOT / "sumo/groups" / name
    d.mkdir(parents=True, exist_ok=True)
    osm, net_f = d / f"{name}.osm.xml", d / f"{name}.net.xml"
    bx = group_box(g, 250)
    if refetch or not osm.exists():
        osm.write_bytes(download(*bx))
        print(f"{osm.relative_to(ROOT)}: {osm.stat().st_size / 1e6:.1f} MB")
    if refetch or not net_f.exists() or net_f.stat().st_mtime < osm.stat().st_mtime:
        build_net(osm, net_f, bx)
    net = sumolib.net.readNet(str(net_f), withInternal=False)

    def xy(lat, lon):
        return net.convertLonLat2XY(lon, lat)
    col, n = SUMO_COLOR[g["status"]], len(g["cameras"])
    shape = " ".join("{:.2f},{:.2f}".format(*xy(lat, lon)) for lon, lat in ROUTES[name])
    L = ['<?xml version="1.0" encoding="UTF-8"?>',
         f"<!-- {name}: route to {g['hospital']}, {n} cameras, {g['status']}. Built by scripts/group_maps.py from",
         "     perception docs/camera_groups.yaml. Road network © OpenStreetMap contributors (ODbL). -->",
         "<additional>",
         f'    <poly id="route" type="route" color="{col}" fill="0" lineWidth="5" layer="10" shape="{shape}"/>']

    def poi(pid, typ, color, lat, lon, label, short, params=()):
        x, y = xy(lat, lon)
        ps = [("label", label), ("gui_label", short), *params]
        return ([f'    <poi id="{pid}" type="{typ}" color="{color}" layer="20" x="{x:.2f}" y="{y:.2f}">']
                + [f"        <param key={quoteattr(k)} value={quoteattr(str(v))}/>" for k, v in ps] + ["    </poi>"])
    L += poi("start", "start", "29,63,191", ROUTES[name][0][1], ROUTES[name][0][0], f"A · start · {g['start']}",
             "A · start")
    L += poi("hospital", "hospital", "26,150,65", *g["hospital_latlon"],
             f"H · {g['hospital']} · {g['hospital_th']}", f"H · {g['hospital']}")
    lane_d = []
    for i, c, en in cam_rows(g):
        L += poi(f"cam_{c['id']}", "camera", col, c["lat"], c["lon"], f"{i} · {c['id']} · {c['name_th']}",
                 f"{i} · {c['id']}", [("n", i), ("id", c["id"]), ("name_th", c["name_th"]), ("name_en", en.rstrip(" †")),
                  ("m_along", c["m_along"]), ("status", g["status"])])
        near = net.getNeighboringLanes(*xy(c["lat"], c["lon"]), 100)
        lane_d.append(min((dd for _, dd in near), default=float("inf")))
    L.append("</additional>")
    (d / f"{name}.poi.xml").write_text("\n".join(L) + "\n")
    (d / f"{name}.sumocfg").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f"<!-- sumo-gui -c sumo/groups/{name}/{name}.sumocfg   (road network © OpenStreetMap contributors, ODbL) -->\n"
        "<configuration>\n    <input>\n"
        f'        <net-file value="{name}.net.xml"/>\n        <additional-files value="{name}.poi.xml"/>\n'
        "    </input>\n    <gui_only>\n        <gui-settings-file value=\"../view.xml\"/>\n    </gui_only>\n"
        "</configuration>\n")
    # route stretches with no SUMO lane within 15 m (e.g. roads that --keep-edges.by-vclass passenger drops)
    rxy = np.array([xy(lat, lon) for lon, lat in ROUTES[name]])
    m = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(rxy, axis=0).T))])
    off = [mi for mi, p in zip(m, rxy) if min((dd for _, dd in net.getNeighboringLanes(*p, 60)), default=99) > 15]
    print(f"{name}: nearest lane per camera (m): " + " ".join(f"{c['id']}:{v:.0f}" for c, v in
                                                              zip(g["cameras"], lane_d))
          + (f"; route off the net at m {min(off):.0f}-{max(off):.0f}" if off else ""))
    return net, {"lane_d": lane_d, "off": (min(off), max(off)) if off else None}


def sumo_map(g, net, zoom=18):
    Wd, Hd, P, ppm = frame(group_box(g, 150), zoom)  # the satellite map's frame, so the two overlay exactly
    proj, (ox, oy) = net.getGeoProj(), net.getLocationOffset()

    def T(shape):  # net x, y -> lon, lat -> panel px
        p = np.asarray(shape, float)
        lon, lat = proj(p[:, 0] - ox, p[:, 1] - oy, inverse=True)
        return np.stack(P(lat, lon), axis=1)
    fig, ax = figure(Wd, Hd, *titles(g), legend(g))
    ax.add_patch(plt.Rectangle((0, 0), Wd, Hd, fc="#f7f7f4", ec="#999999", zorder=0))
    lanes = [ln for ed in net.getEdges() for ln in ed.getLanes()]
    ax.add_collection(LineCollection([T(ln.getShape()) for ln in lanes], colors="#a9a9a9", zorder=1,
                                     linewidths=[max(1.0, ln.getWidth() * ppm * 0.82) for ln in lanes],
                                     capstyle="butt"))
    polys = [T(nd.getShape()) for nd in net.getNodes() if len(nd.getShape()) >= 3]
    ax.add_collection(PolyCollection(polys, facecolors="#6c6c6c", edgecolors="none", zorder=2))
    ax.set_xlim(0, Wd)
    ax.set_ylim(Hd, 0)
    keep = furniture(ax, Wd, Hd, ppm, "Road network © OpenStreetMap contributors (ODbL) · SUMO netconvert · "
                     "grey = lanes, dark grey = junctions")
    overlay(ax, g, P, Wd, Hd, keep)
    save(fig, ROOT / f"data/groups/{g['group']}_sumo.png")


# ---------------------------------------------------------------- docs

def docs(checks):
    L = ["# Camera groups: satellite and SUMO maps", "",
         "Five ambulance-demo routes from `perception/docs/camera_groups.yaml`. Each route ends at a hospital "
         "and has one BMA camera per junction, numbered 1..n in route order. Built by `scripts/group_maps.py`.", "",
         "| group | hospital | length | cameras | largest gap | status |", "|---|---|---|---|---|---|"]
    for g in GROUPS:
        L.append(f"| [{g['group']}](#{g['group']}) | {g['hospital']} | {g['length_m']:,} m | {len(g['cameras'])} "
                 f"| {g['max_gap_m']} m | {g['status']} |")
    L += ["", "- **status:** `recording` = recorded (2026-10-18 to 2026-10-19); `ready` = reviewed, not recorded.",
          "- **Maps:** A = route start, H = hospital, numbered circles = cameras (red = recording, amber = ready). "
          "A circle moved off its spot to avoid an overlap has a leader line to a dot at the true position.",
          "- **Names:** Thai names from the YAML; English names from BMA's list (`perception/data/cameras/"
          "all.csv`, not included in this repo), `–` where BMA has none. † marks an English name that names a different place than the Thai "
          "one (as BMA lists it).",
          "- **Images are local only.** `data/` is gitignored: Esri imagery terms (no redistribution), and PDPA for "
          "camera frames. Rebuild them (Esri tiles and OSM are cached in `data/sat/` and `sumo/groups/`):",
          "  ```", "  python scripts/group_maps.py --group all          # or --group <name>; --refetch to download again",
          "  ```",
          "  Overview of all routes: `data/groups/all_groups_sat.png`.",
          "- **SUMO:** `sumo/groups/<group>/` holds `<group>.osm.xml` (Overpass, route bbox + 250 m), `<group>.net.xml` "
          "(netconvert `--lefthand`, same options as `fetch_osm.py`), `<group>.poi.xml` (POIs `cam_<id>`, `start`, "
          "`hospital`, each with a `label` param `n · id · Thai name`; route polyline `route`) and `<group>.sumocfg`. "
          "`sumo/groups/view.xml` makes sumo-gui label each POI with its short `gui_label` param (`n · id`), since "
          "sumo-gui's font has no Thai glyphs. The networks are derived from OpenStreetMap, © OpenStreetMap "
          "contributors, under the ODbL.",
          f"- Rendered with matplotlib, font {FONT}.", ""]
    for g in GROUPS:
        name = g["group"]
        L += [f"## {name}", "",
              f"{g['start']} → via {g['via']} → **{g['hospital']}** ({g['hospital_th']}) · {g['length_m']:,} m · "
              f"largest gap {g['max_gap_m']} m · **{g['status']}**", "",
              "| # | id | Thai name | English name | m from start |", "|---|---|---|---|---|"]
        for n, c, en in cam_rows(g):
            L.append(f"| {n} | {c['id']} | {c['name_th']} | {en or '–'} | {c['m_along']:,} |")
        ck = checks[name]
        d, worst = max(zip(ck["lane_d"], (c["id"] for c in g["cameras"])))
        off = ck["off"]
        L += ["", f"- Open in SUMO (from `map/`): `sumo-gui -c sumo/groups/{name}/{name}.sumocfg`",
              f"- Images (local only, gitignored): `data/groups/{name}_sat.png`, `data/groups/{name}_sumo.png`",
              f"- SUMO check: every camera is within {d:.0f} m of a lane (furthest: {worst}). "
              + (f"The route has no lane under it from about m {off[0]:,.0f} to m {off[1]:,.0f} (a road the net "
                 "leaves out; `--keep-edges.by-vclass passenger` drops e.g. `highway=service`)." if off else
                 "Every route vertex is within 15 m of a lane."), ""]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/groups.md").write_text("\n".join(L))
    print("docs/groups.md")


VIEW = """<?xml version="1.0" encoding="UTF-8"?>
<!-- sumo-gui view for sumo/groups/*/<group>.sumocfg: constant-size POIs labelled with their gui_label param
     ("n · id"; sumo-gui's font has no Thai glyphs, the full "n · id · Thai name" is in the label param). -->
<viewsettings>
    <scheme name="retina groups">
        <background backgroundColor="white" showGrid="0"/>
        <pois poiTextParam="gui_label" poi_minSize="1" poi_exaggeration="2" poi_constantSize="1" poiText_show="1"
              poiText_size="50" poiText_color="black" poiText_bgColor="255,255,255,200" poiText_constantSize="1"/>
    </scheme>
</viewsettings>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="all", help="group name or 'all'")
    ap.add_argument("--refetch", action="store_true", help="download Esri tiles and OSM again")
    a = ap.parse_args()
    todo = [g for g in GROUPS if a.group in ("all", g["group"])]
    if not todo:
        sys.exit(f"unknown group {a.group}; one of {[g['group'] for g in GROUPS]}")
    (ROOT / "sumo/groups").mkdir(parents=True, exist_ok=True)
    (ROOT / "sumo/groups/view.xml").write_text(VIEW)
    checks = {}
    for g in todo:
        sat_map(g, a.refetch)
        net, checks[g["group"]] = sumo_files(g, a.refetch)
        sumo_map(g, net)
    if a.group == "all":
        overview(a.refetch)
        docs(checks)
