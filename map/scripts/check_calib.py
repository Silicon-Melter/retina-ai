"""Check a camera calibration: LOO error per point and camera frame warped onto the satellite image."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cam2map import geo  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cam", required=True)
ap.add_argument("--frame", required=True)
a = ap.parse_args()

cal = yaml.safe_load(open(f"calib/{a.cam}.yaml"))
pts, origin = cal["points"], cal["origin"]
meta = json.load(open(f"data/sat/{a.cam}.json"))
sat = cv2.imread(f"data/sat/{a.cam}.png")
cam = cv2.imread(a.frame)
H = geo.fit(pts, origin)
errs = geo.loo_errors(pts, origin)

# For every satellite pixel: lat/lon -> metres -> camera pixel (inverse homography), then sample the frame.
h, w = sat.shape[:2]
sx, sy = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
lat, lon = geo.sat_to_latlon(meta, sx, sy)
mx, my = geo.latlon_to_m(origin, lat, lon)
Hi = np.linalg.inv(H)
d = Hi[2, 0] * mx + Hi[2, 1] * my + Hi[2, 2]
u = (Hi[0, 0] * mx + Hi[0, 1] * my + Hi[0, 2]) / d
v = (Hi[1, 0] * mx + Hi[1, 1] * my + Hi[1, 2]) / d
ok = (d * np.sign(Hi[2, 2]) > 0) & (u >= 0) & (u < cam.shape[1] - 1) & (v >= 0) & (v < cam.shape[0] - 1)
warp = cv2.remap(cam, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
out = sat.copy()
out[ok] = (0.5 * sat[ok] + 0.5 * warp[ok]).astype(np.uint8)

S = 2  # upscale so labels are readable
out = cv2.resize(out, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
print(f"{'#':>2} {'px':>12} {'LOO m':>6}  note")
for i, (p, e) in enumerate(zip(pts, errs)):
    tx, ty = geo.latlon_to_sat(meta, *p["latlon"])
    rx, ry = geo.latlon_to_sat(meta, *geo.image_to_latlon(H, origin, *p["px"]))
    cv2.circle(out, (int(tx * S), int(ty * S)), 6, (0, 255, 0), 2)
    cv2.drawMarker(out, (int(rx * S), int(ry * S)), (0, 0, 255), cv2.MARKER_CROSS, 10, 2)
    cv2.putText(out, f"{i} {e:.1f}m", (int(tx * S) + 8, int(ty * S) - 6), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    print(f"{i:>2} {str(p['px']):>12} {e:6.2f}  {p.get('note', '')}")
cv2.putText(out, "Imagery (c) Esri", (8, out.shape[0] - 10), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
print(f"median {np.median(errs):.2f} m, max {np.max(errs):.2f} m, n={len(pts)}")
Path("data/check").mkdir(parents=True, exist_ok=True)
cv2.imwrite(f"data/check/{a.cam}_overlay.png", out)
print(f"data/check/{a.cam}_overlay.png")
