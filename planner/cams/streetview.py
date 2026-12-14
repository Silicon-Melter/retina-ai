"""Google Street View (the official Static API) for calibrating the cameras: the panos near a camera, 360-degree
sweeps, single views with a bearing ruler and an approximate SUMO-lane overlay, and pole triangulation.

    python -m cams.streetview panos --cam 1506                 # panos within 60 m of BMA's GPS (metadata: free)
    python -m cams.streetview sweep --cam 1506 --pano p3 [--pitch 0]
    python -m cams.streetview view --cam 1506 --pano p3 --heading 90 [--pitch 0 --fov 60] [--pole e,n,h] [--no-lanes]
    python -m cams.streetview angle --heading 90 --pitch 0 --fov 60 --u 400 --v 250
    python -m cams.streetview tri --cam 1506 --obs p3:123.5 p7:80.2   # pano:bearing, or e,n:bearing in metres
    python -m cams.streetview height --cam 1506 --pano p3 --at 12.5,-4 --elev 21   # or --dist 18.5 --elev 21

`--pano` takes a short id from `panos` (p1 is the nearest to BMA's GPS) or a Google pano id. Images go to
data/streetview/<cam>/ (gitignored; at most CAP per camera; Google allows caching for 30 days, so delete the folder
when the calibration is done). The key is read from data/google_maps.key and never printed: requests' errors carry
the full URL, so every request error is re-raised without it.

Angles: the API's heading is a compass bearing and its pitch is up-positive, relative to the Street View car. In a
640 px view with f = 320 / tan(fov / 2), pixel column u looks along heading + atan((u - 320) / f) and row v at
pitch + atan((320 - v) / f) above the horizon. The lane overlay puts the Street View camera at the pano's GPS,
2.5 m up and level; Google's pano positions are off by 1-5 m against the Esri imagery and the car may tilt, so the
overlay tells which road is which, not exactly where it is.
"""
import argparse
import json
import math
import re

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw

from cams import geo
from cams.calib_ui import _meta, lanes_near
from cams.render import CYAN, MAGENTA, RED, WHITE, YELLOW, SatView, label, lines, names, pin

API = "https://maps.googleapis.com/maps/api/streetview"
KEY_FILE = geo.ROOT / "data" / "google_maps.key"
CACHE = geo.ROOT / "data" / "streetview"
CAP = 200
SIZE = 640
SV_H = 2.5  # Street View camera height above the road (m), approximate


class StreetViewError(RuntimeError):
    pass


def _get(path, params):
    """GET the API with the key; errors never carry the key or the URL."""
    key = KEY_FILE.read_text().strip()
    try:
        r = requests.get(API + path, params={**params, "key": key}, timeout=30)
    except requests.RequestException as e:
        raise StreetViewError(f"{type(e).__name__} calling streetview{path} (URL withheld: it carries the key)") from None
    if r.status_code != 200:
        raise StreetViewError(f"HTTP {r.status_code} from streetview{path}: {r.text[:300].replace(key, '<key>')}")
    return r


def metadata(pano=None, lat=None, lon=None, radius=50):
    """The pano's metadata (pano_id, location, date), or None where there is no imagery. Free of charge."""
    q = {"pano": pano} if pano else {"location": f"{lat:.7f},{lon:.7f}", "radius": radius, "source": "outdoor"}
    m = _get("/metadata", q).json()
    return m if m.get("status") == "OK" else None


def by(m):
    """'google' for Google's own panos; 'user' for a photo sphere someone uploaded: its position, north and date can
    be far off (one at 1506 says 1970)."""
    return "google" if "Google" in m.get("copyright", "") else "user"


def name(p):
    return f"{p['id']} {p['date']}" + (" user photo sphere" if p.get("by") == "user" else "")


def cam_dir(cam):
    d = CACHE / str(cam)
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_panos(cam, r_m=60, step=10):
    """Panos within r_m of BMA's GPS (the nearest pano to each point of a step grid), nearest first: p1, p2, ..."""
    origin = _meta(cam)["center"]
    seen = {}
    for e in np.arange(-r_m, r_m + 1, step):
        for n in np.arange(-r_m, r_m + 1, step):
            if math.hypot(e, n) > r_m:
                continue
            m = metadata(lat=float(geo.m_to_latlon(origin, e, n)[0]), lon=float(geo.m_to_latlon(origin, e, n)[1]),
                         radius=step)
            if m and m["pano_id"] not in seen:
                pe, pn = geo.latlon_to_m(origin, m["location"]["lat"], m["location"]["lng"])
                seen[m["pano_id"]] = {"pano_id": m["pano_id"], "lat": m["location"]["lat"],
                                      "lon": m["location"]["lng"], "date": m.get("date", "?"), "by": by(m),
                                      "e": round(float(pe), 2), "n": round(float(pn), 2)}
    ps = sorted(seen.values(), key=lambda p: math.hypot(p["e"], p["n"]))
    for i, p in enumerate(ps, 1):
        p["id"] = f"p{i}"
    (cam_dir(cam) / "panos.json").write_text(json.dumps(ps, indent=1))
    return ps


def pano(cam, ref):
    """A pano by short id (from panos.json) or by Google pano id (metadata looked up)."""
    f = cam_dir(cam) / "panos.json"
    for p in json.loads(f.read_text()) if f.exists() else []:
        if ref in (p["id"], p["pano_id"]):
            return p
    m = metadata(pano=ref)
    if not m:
        raise StreetViewError(f"no pano {ref}")
    e, n = geo.latlon_to_m(_meta(cam)["center"], m["location"]["lat"], m["location"]["lng"])
    return {"id": ref, "pano_id": ref, "lat": m["location"]["lat"], "lon": m["location"]["lng"],
            "date": m.get("date", "?"), "by": by(m), "e": round(float(e), 2), "n": round(float(n), 2)}


def image(cam, p, heading, pitch=0.0, fov=90.0):
    """The 640x640 view (BGR), cached; at most CAP downloads per camera."""
    d = cam_dir(cam)
    f = d / f"{re.sub(r'[^A-Za-z0-9_-]', '_', p['pano_id'])}_{heading % 360:.1f}_{pitch:.1f}_{fov:.1f}.jpg"
    if not f.exists():
        if len(list(d.glob("*.jpg"))) >= CAP:
            raise StreetViewError(f"cap of {CAP} Street View images for camera {cam} reached")
        r = _get("", {"size": f"{SIZE}x{SIZE}", "pano": p["pano_id"], "heading": f"{heading % 360:.1f}",
                      "pitch": f"{pitch:.1f}", "fov": f"{fov:.1f}", "return_error_code": "true"})
        f.write_bytes(r.content)
    return cv2.imread(str(f))


def focal(fov):
    return SIZE / 2 / math.tan(math.radians(fov / 2))


def angles(heading, pitch, fov, u, v):
    """(bearing, elevation) in degrees of pixel (u, v) of a view."""
    f = focal(fov)
    return (heading + math.degrees(math.atan((u - SIZE / 2) / f))) % 360, pitch + math.degrees(math.atan((SIZE / 2 - v) / f))


def sv_pose(p, heading, pitch, fov):
    """The view as a geo pose (metres around the camera's origin): at the pano, SV_H up, level."""
    return {"x": p["e"], "y": p["n"], "h": SV_H, "yaw": heading, "pitch": -pitch, "roll": 0.0, "f": focal(fov),
            "aspect": 1.0}


def view(cam, p, heading, pitch=0.0, fov=90.0, pole=None, lanes=True):
    """One view with a bearing ruler (top), an elevation ruler (left), lanes and names, and the pole if given."""
    img = cv2.cvtColor(image(cam, p, heading, pitch, fov), cv2.COLOR_BGR2RGB)
    m = (40, 26)
    out = Image.new("RGB", (SIZE + m[0], SIZE + m[1]), (25, 27, 31))
    out.paste(Image.fromarray(img), m)
    d = ImageDraw.Draw(out)
    f = focal(fov)
    for k in range(math.ceil(-fov / 2), math.floor(fov / 2) + 1):
        x = m[0] + SIZE / 2 + f * math.tan(math.radians(k))
        b = (heading + k) % 360
        big = round(b) % 5 == 0
        d.line([(x, m[1] - (8 if big else 3)), (x, m[1])], fill=WHITE)
        if round(b) % 10 == 0:
            label(d, (x - 10, 2), f"{round(b) % 360}", WHITE, 11)
    for k in range(math.ceil(-fov / 2), math.floor(fov / 2) + 1):
        y = m[1] + SIZE / 2 - f * math.tan(math.radians(k))
        e = pitch + k
        d.line([(m[0] - (8 if round(e) % 5 == 0 else 3), y), (m[0], y)], fill=WHITE)
        if round(e) % 5 == 0:
            label(d, (2, y - 7), f"{round(e):+d}", WHITE, 11)
    pose = sv_pose(p, heading, pitch, fov)
    shift = lambda u, v: np.stack([u + m[0], v + m[1]], axis=1)
    if lanes:
        items = []
        origin = _meta(cam)["center"]
        for ln in lanes_near(cam):
            e, n = geo.latlon_to_m(origin, *np.array(ln["latlon"]).T)
            u, v = geo.project3d(pose, np.stack([e, n, np.zeros_like(e)], axis=1), (SIZE, SIZE))
            pts = shift(u, v)
            lines(d, pts, CYAN, 2)
            items.append((ln["name"], pts))
        names(d, items, (m[0], m[1], out.width, out.height))
    if pole is not None:
        e, n, h = pole
        u, v = geo.project3d(pose, [[e, n, 0.0], [e, n, h]], (SIZE, SIZE))
        if np.all(np.isfinite(u)):
            (x0, y0), (x1, y1) = shift(u, v)
            d.line([(x0, y0), (x1, y1)], fill=MAGENTA, width=3)
            d.ellipse([x1 - 6, y1 - 6, x1 + 6, y1 + 6], outline=MAGENTA, width=3)
            label(d, (x1 + 8, y1 - 8), f"candidate camera {h:g} m (approx.)", MAGENTA, 12)
    label(d, (m[0] + 6, out.height - 22), f"{name(p)}  heading {heading:g}  pitch {pitch:g}  fov {fov:g}"
          f"{'  lanes approximate' if lanes else ''}", YELLOW, 13)
    return out


def sweep(cam, p, pitch=0.0):
    """360 degrees as 8 views of fov 90 (2 rows x 4), 360 px each, labelled by heading."""
    tile = 360
    out = Image.new("RGB", (4 * tile, 2 * tile), (0, 0, 0))
    d = ImageDraw.Draw(out)
    f = focal(90) * tile / SIZE
    for i, h in enumerate(range(0, 360, 45)):
        img = cv2.cvtColor(cv2.resize(image(cam, p, h, pitch, 90), (tile, tile), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB)
        x0, y0 = (i % 4) * tile, (i // 4) * tile
        out.paste(Image.fromarray(img), (x0, y0))
        for k in range(-45, 46, 5):
            x = x0 + tile / 2 + f * math.tan(math.radians(k))
            d.line([(x, y0), (x, y0 + (10 if k % 15 == 0 else 4))], fill=WHITE)
            if k % 15 == 0 and abs(k) < 45:
                label(d, (x - 10, y0 + 10), f"{(h + k) % 360}", WHITE, 10)
        label(d, (x0 + 6, y0 + tile - 22), f"{name(p)}  heading {h}  pitch {pitch:g}", YELLOW, 13)
    return out


def panos_png(cam, ps):
    meta = _meta(cam)
    sat = cv2.imread(str(geo.ROOT / "data" / "sat" / f"{cam}.png"))
    sv = SatView(meta, sat, meta["center"], (-70, -70, 70, 70))
    out = sv.base(cv2.cvtColor(sv.crop, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(out)
    sv.grid(d, major_only=True)
    for ln in lanes_near(cam):
        e, n = geo.latlon_to_m(meta["center"], *np.array(ln["latlon"]).T)
        lines(d, np.stack(sv.c(e, n), axis=1), CYAN, 1)
    pin(d, sv.c(0, 0), RED, "BMA GPS")
    for p in ps:
        x, y = sv.c(p["e"], p["n"])
        c = (170, 170, 170) if p.get("by") == "user" else YELLOW
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=c, outline=(0, 0, 0))
        label(d, (x + 6, y - 7), f"{p['id']} {p['date']}", c, 12)
    label(d, (60, 30), "yellow: Google's panos; grey: user photo spheres (position, north, date unreliable)", WHITE, 13)
    return out


def triangulate(rays):
    """rays: [(e, n, bearing)] -> (the (e, n) closest to all rays, each ray's miss distance, whether the point is
    ahead of each ray)."""
    A, b, ds = np.zeros((2, 2)), np.zeros(2), []
    for e, n, brg in rays:
        d = np.array([math.sin(math.radians(brg)), math.cos(math.radians(brg))])
        P = np.eye(2) - np.outer(d, d)
        A += P
        b += P @ [e, n]
        ds.append(d)
    x = np.linalg.solve(A, b)
    miss, ahead = [], []
    for (e, n, _), d in zip(rays, ds):
        r = x - [e, n]
        miss.append(float(abs(d[0] * r[1] - d[1] * r[0])))
        ahead.append(bool(r @ d > 0))
    return x, miss, ahead


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("panos")
    s.add_argument("--cam", type=int, required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--cam", type=int, required=True)
    s.add_argument("--pano", required=True)
    s.add_argument("--pitch", type=float, default=0.0)
    s = sub.add_parser("view")
    s.add_argument("--cam", type=int, required=True)
    s.add_argument("--pano", required=True)
    s.add_argument("--heading", type=float, required=True)
    s.add_argument("--pitch", type=float, default=0.0)
    s.add_argument("--fov", type=float, default=90.0)
    s.add_argument("--pole")
    s.add_argument("--no-lanes", action="store_true")
    s = sub.add_parser("angle")
    for k in ("heading", "pitch", "fov", "u", "v"):
        s.add_argument(f"--{k}", type=float, required=True)
    s = sub.add_parser("tri")
    s.add_argument("--cam", type=int, required=True)
    s.add_argument("--obs", nargs="+", required=True)
    s = sub.add_parser("height")
    s.add_argument("--cam", type=int)
    s.add_argument("--pano")
    s.add_argument("--at")
    s.add_argument("--dist", type=float)
    s.add_argument("--elev", type=float, required=True)
    a = ap.parse_args()

    if a.cmd == "panos":
        ps = find_panos(a.cam)
        for p in ps:
            print(f"{p['id']:>4} {p['date']:>8} {p['by']:>6}  E{p['e']:+7.1f} N{p['n']:+7.1f}  {p['pano_id']}")
        print("user = a photo sphere someone uploaded: its position, north and date can be far off. Take bearings "
              "and positions from Google's panos only.")
        f = cam_dir(a.cam) / "panos.png"
        panos_png(a.cam, ps).save(f)
        print("wrote", f)
    elif a.cmd == "sweep":
        p = pano(a.cam, a.pano)
        f = cam_dir(a.cam) / f"sweep_{p['id']}_p{a.pitch:g}.png"
        sweep(a.cam, p, a.pitch).save(f)
        print(f"{name(p)} at E{p['e']:+.1f} N{p['n']:+.1f}; wrote {f}")
    elif a.cmd == "view":
        p = pano(a.cam, a.pano)
        pole = [float(v) for v in a.pole.split(",")] if a.pole else None
        f = cam_dir(a.cam) / f"view_{p['id']}_h{a.heading:g}_p{a.pitch:g}_f{a.fov:g}.png"
        view(a.cam, p, a.heading, a.pitch, a.fov, pole, not a.no_lanes).save(f)
        print(f"{name(p)} at E{p['e']:+.1f} N{p['n']:+.1f}; wrote {f}")
    elif a.cmd == "angle":
        b, e = angles(a.heading, a.pitch, a.fov, a.u, a.v)
        print(f"bearing {b:.1f} deg, elevation {e:+.1f} deg")
    elif a.cmd == "tri":
        rays = []
        for o in a.obs:
            where, brg = o.rsplit(":", 1)
            if "," in where:
                e, n = (float(v) for v in where.split(","))
            else:
                p = pano(a.cam, where)
                e, n = p["e"], p["n"]
            rays.append((e, n, float(brg)))
        x, miss, ahead = triangulate(rays)
        lat, lon = geo.m_to_latlon(_meta(a.cam)["center"], *x)
        print(f"E{x[0]:+.2f} N{x[1]:+.2f} m ({float(lat):.7f}, {float(lon):.7f}); per-ray miss: "
              + ", ".join(f"{m:.2f} m{'' if ok else ' (BEHIND the pano: wrong bearing?)'}" for m, ok in zip(miss, ahead)))
    elif a.cmd == "height":
        if a.dist is None:
            p = pano(a.cam, a.pano)
            e, n = (float(v) for v in a.at.split(","))
            a.dist = math.hypot(e - p["e"], n - p["n"])
        for de in (-1, 0, 1):
            print(f"elevation {a.elev + de:+.1f} deg at {a.dist:.1f} m: height {SV_H + a.dist * math.tan(math.radians(a.elev + de)):.1f} m")


if __name__ == "__main__":
    main()
