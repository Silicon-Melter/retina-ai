"""Download Esri World Imagery tiles around a point and stitch them into one PNG + JSON."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cam2map.geo import latlon_to_px  # noqa: E402

URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
WAYBACK = ("https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/"
           "tile/{r}/{z}/{y}/{x}")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def fetch(zoom, x0, y0, x1, y1, out, release=None, **meta):
    """Stitch global Web-Mercator pixels [x0, x1) x [y0, y1) at zoom -> <out>.png + <out>.json. Returns (img, meta)."""
    tx0, ty0, tx1, ty1 = x0 // 256, y0 // 256, x1 // 256, y1 // 256
    big = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
    s = requests.Session()
    s.headers["User-Agent"] = UA
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            url = WAYBACK.format(r=release, z=zoom, y=ty, x=tx) if release else URL.format(z=zoom, y=ty, x=tx)
            resp = s.get(url, timeout=30)
            resp.raise_for_status()
            tile = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR)
            big[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = tile
            time.sleep(0.2)
    img = big[y0 - ty0 * 256:y1 - ty0 * 256, x0 - tx0 * 256:x1 - tx0 * 256]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out.with_suffix(".png")), img)
    meta = {"zoom": zoom, "x0": x0, "y0": y0, "width": img.shape[1], "height": img.shape[0], **meta,
            "source": "Esri World Imagery", "release": release}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return img, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--zoom", type=int, default=19)
    ap.add_argument("--radius-m", type=float, default=120)
    ap.add_argument("--release", help="Esri Wayback release id (archived World Imagery); default = current")
    ap.add_argument("--out", required=True, help="output stem, e.g. data/sat/1654")
    a = ap.parse_args()

    cx, cy = latlon_to_px(a.zoom, a.lat, a.lon)
    m_per_px = 2 * math.pi * 6378137.0 * math.cos(math.radians(a.lat)) / (256 * 2**a.zoom)
    r = a.radius_m / m_per_px
    img, _ = fetch(a.zoom, int(cx - r), int(cy - r), int(cx + r), int(cy + r), a.out, a.release,
                   center=[a.lat, a.lon], m_per_px=m_per_px)
    print(f"{Path(a.out).with_suffix('.png')}: {img.shape[1]}x{img.shape[0]} px, {m_per_px:.3f} m/px, zoom {a.zoom}")
