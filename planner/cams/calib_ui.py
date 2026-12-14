"""Calibration review UI: `python -m cams.calib_ui [--port 8090]`, served on 127.0.0.1 only (stdlib http.server)."""
import argparse
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pandas as pd
import sumolib
import yaml

from cams import geo

ROOT = geo.ROOT
CALIB_DIR = ROOT / "calib"  # tests monkeypatch this
HTML = Path(__file__).with_name("calib_ui.html")
DET_DIR = ROOT / "data" / "det" / "2026-10-19_0900"
POIS = ROOT / "data" / "osm" / "pois_raw.json"  # Overpass export of named OSM features: nwr["name"][!"highway"] in 13.7485,100.4920,13.7600,100.5135
DET_DIRS = {1654: ROOT / "data" / "det" / "1654_viewB"}  # per-camera heat source (default DET_DIR); built by cams.prepare_1654
NET_1654 = ROOT.parent / "map" / "sumo" / "1654.net.xml"  # 1654 is not in the Hua Chiew net
_nets, _net_lock, _lanes = {}, threading.Lock(), {}


def _meta(cam):
    return json.loads((ROOT / "data" / "sat" / f"{cam}.json").read_text())


def sat_dates(cam):
    """Dated Esri Wayback copies of the camera's satellite crop (data/sat/<cam>_<date>.png, same window and meta as
    data/sat/<cam>.png, fetched 2026-11-04 because the expressway shadow hides the lane paint in the default one)."""
    return sorted((f.stem.split("_", 1)[1] for f in (ROOT / "data" / "sat").glob(f"{cam}_*.png")), reverse=True)


def frame_path(cam):
    """The camera frame the points are clicked on: <cam>_0900.jpg (BMA cameras) or <cam>.jpg (a site camera's grab)."""
    d = ROOT / "data" / "calib_frames"
    return next((f for f in (d / f"{cam}_0900.jpg", d / f"{cam}.jpg") if f.exists()), d / f"{cam}_0900.jpg")


def default_calib(cam):
    f = frame_path(cam)
    calib = {"camera": cam, "frame": [352, 288], "frame_ref": str(f.relative_to(ROOT)),
             "satellite": f"data/sat/{cam}.json", "origin": _meta(cam)["center"], "reviewed": False, "points": []}
    if cam in geo.SITE_CAMS:
        img = cv2.imread(str(f))
        calib.update(frame=[img.shape[1], img.shape[0]] if img is not None else [1280, 720], far_m=geo.FAR_M)
    return calib


def load_calib(cam):
    f = CALIB_DIR / f"{cam}.yaml"
    return yaml.safe_load(f.read_text()) if f.exists() else default_calib(cam)


def save_calib(calib):
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    (CALIB_DIR / f"{calib['camera']}.yaml").write_text(yaml.safe_dump(calib, sort_keys=False, allow_unicode=True))


def lanes_near(cam):
    """Lane polylines (lat/lon) whose shape comes within 150 m of the camera origin; vertices beyond 250 m are cut."""
    with _net_lock:
        if cam not in _nets:
            if cam == 1654:
                path = NET_1654
            elif cam in geo.SITE_CAMS:
                path = (ROOT / yaml.safe_load((ROOT / "config" / f"site_{cam}.yaml").read_text())["net"]).resolve()
            else:
                path = (ROOT / yaml.safe_load((ROOT / "config" / "huachiew.yaml").read_text())["net"]).resolve()
            _nets[cam] = sumolib.net.readNet(str(path))
        _net = _nets[cam]
        if cam not in _lanes:
            lat0, lon0 = _meta(cam)["center"]  # every calibration's origin; never read calib/ here
            ox, oy = _net.convertLonLat2XY(lon0, lat0)
            out = []
            for edge in _net.getEdges():
                for lane in edge.getLanes():
                    if lane.getID().startswith(":"):
                        continue
                    pts = np.array(lane.getShape())[:, :2]
                    dense = [pts[0]]
                    for a, b in zip(pts[:-1], pts[1:]):  # one vertex per ~10 m so distances are not vertex-only
                        k = max(1, int(np.hypot(*(b - a)) // 10))
                        dense += [a + (b - a) * (i / k) for i in range(1, k + 1)]
                    d = np.hypot(*(np.array(dense) - [ox, oy]).T)
                    if d.min() <= 150:
                        ll = [_net.convertXY2LonLat(*p) for p, di in zip(dense, d) if di <= 250]
                        out.append({"id": lane.getID(), "name": edge.getName(), "latlon": [[la, lo] for lo, la in ll]})
            _lanes[cam] = out
        return _lanes[cam]


def _px(calib, H, ll):
    ll = np.array(ll, float).reshape(-1, 2)
    u, v = geo.latlon_to_image(calib, H, ll[:, 0], ll[:, 1])
    return [None if math.isnan(a) or math.isnan(b) else [float(a), float(b)] for a, b in zip(u, v)]


footprint = geo.footprint


def heat_png(cam):
    """Where the detected vehicles stood (box bottom centres, 30 min) as an RGBA overlay: the driven lanes. A site
    camera has no detections on file: a clear image."""
    if cam in geo.SITE_CAMS:
        return cv2.imencode(".png", np.zeros((8, 8, 4), np.uint8))[1].tobytes()
    df = pd.read_parquet(DET_DIRS.get(cam, DET_DIR) / f"{cam}.parquet", columns=["x1", "x2", "y2"])
    h, _, _ = np.histogram2d(df.y2.clip(0, 287), ((df.x1 + df.x2) / 2).clip(0, 351), bins=[288, 352],
                             range=[[0, 288], [0, 352]])
    h = np.log1p(cv2.GaussianBlur(h, (0, 0), 1.5))
    a = (255 * h / max(h.max(), 1e-9)).astype(np.uint8)
    rgba = np.dstack([np.full_like(a, 255), np.zeros_like(a), np.full_like(a, 255), a])  # magenta, alpha = density
    return cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))[1].tobytes()


def pois_near(cam, r_m=200.0):
    """Named OSM features (buildings, temples, shops, gates...) within r_m of the camera, as [{name, latlon}]."""
    if not POIS.exists():
        return []
    origin = _meta(cam)["center"]
    out = []
    for e in json.loads(POIS.read_text())["elements"]:
        c = e.get("center", e)
        if "lat" not in c:
            continue
        x, y = geo.latlon_to_m(origin, c["lat"], c["lon"])
        if math.hypot(x, y) <= r_m:
            out.append({"name": e["tags"].get("name:en") or e["tags"]["name"], "latlon": [c["lat"], c["lon"]]})
    return out


def fit_api(cam, body):
    """Homography from body["pose"] when given, else from the points (>= 4) or, when body["lines"] is non-empty, from
    points and lines together (geo.fit_full); per-point and per-line ground error, overlays."""
    pts, lines, pose = body.get("points", []), body.get("lines") or [], body.get("pose")
    saved = load_calib(cam)
    calib = {"origin": body.get("origin") or saved["origin"], "frame": body.get("frame") or saved.get("frame", [352, 288]),
             "k1": saved.get("k1")}  # the lens term is set by cams.lens, not in the UI
    pts, lines = geo.straight({**calib, "points": pts, "lines": lines})
    line_err, line_loo = [], []
    if pose:
        H = geo.pose_homography(pose)
        loo, mean = [None] * len(pts), None
    elif lines:
        try:
            H = geo.fit_full(pts, lines, calib["origin"])
        except ValueError as e:
            return {"ok": False, "reason": str(e)}
        if len(pts) + len(lines) >= 5:
            loo, line_loo = geo.loo_items(pts, lines, calib["origin"])
            vals = [v for v in loo + line_loo if v is not None]
            mean = float(np.mean(vals)) if vals else None
        else:
            loo, line_loo, mean = [None] * len(pts), [None] * len(lines), None
    else:
        if len(pts) < 4:
            return {"ok": False, "reason": "need at least 4 points (or use the camera pose)"}
        H = geo.fit_oriented(pts, calib["origin"])
        if H is None:
            return {"ok": False, "reason": "homography failed"}
        loo = geo.loo_errors(pts, calib["origin"]) if len(pts) >= 5 else [None] * len(pts)  # leave-one-out needs 4 left
        mean = float(np.mean(loo)) if len(pts) >= 5 else None
    if lines:
        err, line_err = geo.item_errors(pts, lines, calib["origin"], H)
    else:
        err = []  # distance on the ground between where the pixel lands and the point's lat/lon
        for p in pts:
            x, y = geo.apply(H, np.array([p["px"][0]]), np.array([p["px"][1]]))
            gx, gy = geo.latlon_to_m(calib["origin"], *p["latlon"])
            w = H[2] @ [*p["px"], 1.0]
            err.append(float(math.hypot(x[0] - gx, y[0] - gy)) if w > 0 else None)
    if not lines or pose:
        line_loo = [None] * len(lines)
        line_err = line_err or [None] * len(lines)
    g = np.arange(-60, 61, 5)
    s = np.arange(-60, 61, 1)
    grid = []
    for c in g:
        for x, y in ((np.full_like(s, c), s), (s, np.full_like(s, c))):
            grid.append(_px(calib, H, np.stack(geo.m_to_latlon(calib["origin"], x, y), axis=1)))
    return {"ok": True, "loo_m": loo, "mean_loo_m": mean, "err_m": err, "line_err_m": line_err,
            "line_loo_m": line_loo, "H": H.tolist(),
            "lanes_px": {l["id"]: _px(calib, H, l["latlon"]) for l in lanes_near(cam)}, "grid_px": grid,
            "footprint": footprint(H, calib["origin"], calib["frame"], body.get("far_m") or saved.get("far_m", 150.0),
                                   calib["k1"])}


def validate(cam, body):
    if not isinstance(body, dict) or body.get("camera") != cam:
        return "camera id does not match"
    if not isinstance(body.get("points"), list):
        return "points must be a list"
    for i, p in enumerate(body["points"]):
        for k in ("px", "latlon"):
            v = p.get(k) if isinstance(p, dict) else None
            if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)):
                return f"point {i}: {k} must be [number, number]"
    lines = body.get("lines", [])
    if not isinstance(lines, list):
        return "lines must be a list"
    for i, ln in enumerate(lines):
        for k in ("px", "latlon"):
            v = ln.get(k) if isinstance(ln, dict) else None
            if not (isinstance(v, list) and len(v) >= 2 and all(
                    isinstance(q, list) and len(q) == 2 and all(isinstance(x, (int, float)) for x in q) for q in v)):
                return f"line {i}: {k} must be at least 2 [number, number] pairs"
    return None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, data, ctype="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def cam(self):
        part = self.path.split("?")[0].rstrip("/").split("/")[-1]
        return int(part) if part.isdigit() and int(part) in geo.UI_CAMS else None

    def do_GET(self):
        p, cam = self.path.split("?")[0], self.cam()
        try:
            if p == "/":
                self.send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            elif p == "/api/cams":
                self.send(200, [{"id": c, "n_points": len(load_calib(c)["points"]), "reviewed": bool(load_calib(c).get("reviewed")),
                                "label": geo.UI_LABELS.get(c, "")} for c in geo.UI_CAMS
                               if c not in geo.SITE_CAMS or (ROOT / "data" / "sat" / f"{c}.json").exists()])
            elif cam is None:
                self.send(404, {"error": "not found"})
            elif p.startswith("/frame/"):
                self.send(200, frame_path(cam).read_bytes(), "image/jpeg")
            elif p.startswith("/sat/"):
                date = parse_qs(urlparse(self.path).query).get("date", [""])[0]
                name = f"{cam}_{date}" if date in sat_dates(cam) else str(cam)
                self.send(200, (ROOT / "data" / "sat" / f"{name}.png").read_bytes(), "image/png")
            elif p.startswith("/api/sats/"):
                self.send(200, sat_dates(cam))
            elif p.startswith("/api/calib/"):
                self.send(200, {**load_calib(cam), "sat_meta": _meta(cam)})
            elif p.startswith("/api/lanes/"):
                self.send(200, lanes_near(cam))
            elif p.startswith("/api/pois/"):
                self.send(200, pois_near(cam))
            elif p.startswith("/heat/"):
                self.send(200, heat_png(cam), "image/png")
            else:
                self.send(404, {"error": "not found"})
        except FileNotFoundError as e:
            self.send(404, {"error": str(e)})

    def do_POST(self):
        p, cam = self.path.split("?")[0], self.cam()
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            return self.send(400, {"error": "bad json"})
        if cam is None:
            return self.send(404, {"error": "not found"})
        try:
            if p.startswith("/api/fit/"):
                self.send(200, fit_api(cam, body))
            elif p.startswith("/api/fitpose/"):
                if len(body.get("points", [])) < 4:
                    return self.send(200, {"ok": False, "reason": "fitting the pose needs at least 4 points"})
                self.send(200, {"ok": True, "pose": geo.fit_pose(body["points"], body["origin"], body["pose"])})
            elif p.startswith("/api/save/"):
                err = validate(cam, body)
                if err:
                    return self.send(400, {"error": err})
                body.pop("sat_meta", None)
                save_calib(body)
                self.send(200, {"ok": True})
            else:
                self.send(404, {"error": "not found"})
        except Exception as e:  # keep the UI alive on bad input
            self.send(400, {"error": f"{type(e).__name__}: {e}"})


def make_server(port=8090, host="127.0.0.1"):
    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="127.0.0.1", help="the tailnet address to calibrate a field camera from a laptop")
    a = ap.parse_args()
    srv = make_server(a.port, a.host)
    print(f"calibration UI on http://{a.host}:{srv.server_port}/")
    srv.serve_forever()
