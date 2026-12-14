"""A field camera site for the live twin: its config, road net, background traffic, buildings, satellite crop and one
camera frame for the calibration UI.

    python -m twin.site --cam 9001 --lat 13.7299 --lon 100.7782 [--radius-m 1000] [--period 3.0]
    python -m twin.site --cam 9001 --frame-from rtsp://127.0.0.1:8554/live     (only the frame; the site exists)

With --lat/--lon it writes config/site_<cam>.yaml (no `camera_lanes`: twin.server aligns by position inside the
calibration's footprint), fetches the roads and buildings of the box from Overpass (raw files under net/, as the other
nets), builds the net, the mid demand (one background trip every --period s) and the buildings, and stitches the
satellite crop data/sat/<cam>.png (Esri World Imagery, through map's fetch_sat, read-only). --frame-from saves
the stream's newest frame as data/calib_frames/<cam>.jpg (gitignored; it stays on this PC). --rails writes the railway
tracks and platforms within 600 m (OpenStreetMap API) to net/site_<cam>_rail.json, which the viewer draws. Then:
    python -m cams.calib_ui [--host <tailnet address>]         click points or lines, save -> calib/<cam>.yaml
    python -m cams.site_file --cam <cam> --out <perception>/lanes/<cam>.yaml
    python -m twin.server --config config/site_<cam>.yaml [--host <tailnet address>]
Roads and buildings © OpenStreetMap contributors (ODbL).
"""
import argparse
import math
import subprocess
import sys
from datetime import date

from twin.paths import ROOT

CONFIG = """# Field camera site {cam} (python -m twin.site, {day}): car roads within about {r:.0f} m of the camera, background
# traffic only. No `camera_lanes`: twin/server.py aligns by position inside the footprint of calib/{cam}.yaml.
net: data/net/site_{cam}.net.xml
data: data/site_{cam}
coords: latlon
camera: {cam}
camera_latlon: [{lat}, {lon}]
background: true
background_period: {{low: {low}, mid: {mid}, high: {mid}}}   # s between trips
observed_only: true   # twin.server shows only what the camera sees: no background traffic (false: the traffic above)
build:
  box: [{s:.5f}, {w:.5f}, {n:.5f}, {e:.5f}]   # s, w, n, e
  osm: net/site_{cam}.osm.xml.gz
  impute_lanes: true
"""


def grab(src, out):
    """The stream's (or file's) frame about 2 s in, as a JPEG."""
    import av
    live = src.startswith("rtsp://")
    with av.open(src, options={"rtsp_transport": "tcp"} if live else None, timeout=(10, 10) if live else None) as c:
        for f in c.decode(c.streams.video[0]):
            if f.time is None or f.time >= 2:
                break
    out.parent.mkdir(parents=True, exist_ok=True)
    f.to_image().save(out, quality=95)
    print(f"{out}: {f.width}x{f.height}")


def rails(cam, lat, lon, radius_m=600):
    """Railway tracks and platforms near the camera -> net/site_<cam>_rail.json ({tracks, platforms}: lon/lat paths)."""
    import json
    import requests
    dlat = radius_m / 111320
    dlon = dlat / math.cos(math.radians(lat))
    r = requests.get("https://api.openstreetmap.org/api/0.6/map.json", timeout=120,
                     params={"bbox": f"{lon - dlon:.5f},{lat - dlat:.5f},{lon + dlon:.5f},{lat + dlat:.5f}"},
                     headers={"User-Agent": "retina-ai research"})
    r.raise_for_status()
    els = r.json()["elements"]
    node = {e["id"]: [round(e["lon"], 6), round(e["lat"], 6)] for e in els if e["type"] == "node"}
    out = {"tracks": [], "platforms": []}
    for e in els:
        kind = e.get("tags", {}).get("railway") if e["type"] == "way" else None
        if kind in ("rail", "light_rail", "platform") and int(e["tags"].get("layer", 0)) <= 0:
            out["platforms" if kind == "platform" else "tracks"].append([node[n] for n in e["nodes"] if n in node])
    path = ROOT / "net" / f"site_{cam}_rail.json"
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    cfg = ROOT / "config" / f"site_{cam}.yaml"
    if "\nrail:" not in cfg.read_text():
        cfg.write_text(cfg.read_text() + f"rail: net/site_{cam}_rail.json\n")
    print(f"{path.name}: {len(out['tracks'])} tracks, {len(out['platforms'])} platforms")


def satellite(cam, lat, lon, radius_m=150, zoom=19):
    sys.path.insert(0, str(ROOT.parent / "map" / "scripts"))
    from fetch_sat import fetch, latlon_to_px
    cx, cy = latlon_to_px(zoom, lat, lon)
    m_per_px = 2 * math.pi * 6378137.0 * math.cos(math.radians(lat)) / (256 * 2 ** zoom)
    r = radius_m / m_per_px
    img, _ = fetch(zoom, int(cx - r), int(cy - r), int(cx + r), int(cy + r), ROOT / "data" / "sat" / str(cam),
                   center=[lat, lon], m_per_px=m_per_px)
    print(f"data/sat/{cam}.png: {img.shape[1]}x{img.shape[0]} px, {m_per_px:.3f} m/px")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cam", type=int, required=True, help="numeric id of the field camera, e.g. 9001")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--radius-m", type=float, default=1000)
    ap.add_argument("--period", type=float, default=3.0, help="s between background trips at mid demand")
    ap.add_argument("--frame-from", help="stream or video file to take the calibration frame from")
    ap.add_argument("--rails", action="store_true", help="fetch the railway tracks near the camera (the site exists)")
    a = ap.parse_args()
    cfg = ROOT / "config" / f"site_{a.cam}.yaml"
    if a.lat is not None:
        dlat = a.radius_m / 111320
        dlon = dlat / math.cos(math.radians(a.lat))
        cfg.write_text(CONFIG.format(cam=a.cam, day=date.today(), r=a.radius_m, lat=a.lat, lon=a.lon, mid=a.period,
                                     low=2 * a.period, s=a.lat - dlat, w=a.lon - dlon, n=a.lat + dlat, e=a.lon + dlon))
        for mod, extra in (("net.build", ["--refetch"]), ("sim.demand", ["--levels", "mid"]),
                           ("twin.buildings", ["--refetch"])):
            subprocess.run([sys.executable, "-m", mod, "--config", str(cfg), *extra], check=True, cwd=ROOT)
        satellite(a.cam, a.lat, a.lon)
    if a.rails:
        import yaml
        rails(a.cam, *yaml.safe_load(cfg.read_text())["camera_latlon"])
    if a.frame_from:
        grab(a.frame_from, ROOT / "data" / "calib_frames" / f"{a.cam}.jpg")


if __name__ == "__main__":
    main()
