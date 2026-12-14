"""Anonymous observation of one camera frame for the twin server: vehicle positions (lat/lon + class + lane) and lane
counts, nothing else. No pixels, boxes, scores, colours, track ids or frame sizes ever leave the edge (PDPA).

Schema v1 (exactly these keys):
  {"cam", "ts", "view_ok", "objects": [{"cls", "lat", "lon", "lane"}], "lanes": [{"lane", "count", "queue", "moto"}]}
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from perception.lanes import drop_masked, inside
from perception.view import unshift

_ROOT = Path(__file__).resolve().parents[1]
# the planner is the sibling folder planner/ of this repository (or one level higher)
PLANNER = next((p for p in (_ROOT.parent / "planner", _ROOT.parent.parent / "planner") if p.exists()),
               _ROOT.parent / "planner")
sys.path.insert(0, str(PLANNER))
try:
    from cams import geo  # noqa: E402
except ImportError:  # an edge device has this repo only: a site file (SiteGround) needs no planner
    geo = None

MIN_V = 135  # reference-frame v above which the ground homography is trusted (farther is too shallow), as showcase_1654
DECIMALS = 5  # ~1.1 m


class Ground:
    """Frame box -> lat/lon through the hand calibration (calib/<cam>.yaml of the planner), as scripts/showcase_1654.py."""

    def __init__(self, cam, view):
        self.calib = geo.load(int(cam))
        self.H = geo.homography(self.calib)
        co = view.offset(cv2.imread(str(PLANNER / self.calib["frame_ref"])))
        self.co = co or (0.0, 0.0)  # the calibration frame's offset from the lane file's reference

    def latlon(self, box, off):
        """(lat, lon) of the bottom-centre of a frame box (cls, score, x1, y1, x2, y2) or (x1, y1, x2, y2), or None when
        it lies above MIN_V in reference coordinates."""
        x1, y1, x2, y2 = box[-4:]
        v_ref = y2 - off[1]
        if v_ref < MIN_V:
            return None
        lat, lon = geo.image_to_latlon(self.calib, self.H, (x1 + x2) / 2 - off[0] + self.co[0], v_ref + self.co[1])
        return round(float(lat), DECIMALS), round(float(lon), DECIMALS)


class SiteGround:
    """Frame box -> lat/lon through a site file: a lane file with `origin` [lat, lon] and `H` the calibration's
    image -> local metres matrix (east, north around origin), written by the planner's cams.site_file. No view
    registration and no other repo."""
    R = 6378137.0  # as map cam2map.geo

    def __init__(self, cfg):
        self.H, self.origin, self.far_m = cfg["H"], cfg["origin"], cfg.get("far_m", 100.0)
        self.k1, self.frame = cfg.get("k1") or 0.0, cfg.get("frame")  # lens term, as planner cams.geo.undistort

    def latlon(self, box, off):
        """(lat, lon) of the bottom-centre of a frame box, or None above the horizon or beyond far_m of the origin."""
        x1, y1, x2, y2 = box[-4:]
        u, v = (x1 + x2) / 2 - off[0], y2 - off[1]
        if self.k1:  # the wide lens's bend taken out before the plane mapping
            cx, cy = self.frame[0] / 2, self.frame[1] / 2
            dx, dy = (u - cx) / cx, (v - cy) / cx
            f = 1 / (1 + self.k1 * (dx * dx + dy * dy))
            u, v = cx + cx * dx * f, cy + cx * dy * f
        x, y, w = self.H @ [u, v, 1.0]
        if w <= 0 or math.hypot(x / w, y / w) > self.far_m:
            return None
        lat = self.origin[0] + math.degrees(y / w / self.R)
        lon = self.origin[1] + math.degrees(x / w / (self.R * math.cos(math.radians(self.origin[0]))))
        return round(lat, DECIMALS), round(lon, DECIMALS)


def observation(cam, ts, off, dets, states, ground, cfg):
    """The schema-v1 dict. off is the frame's view offset (None: off-view, nothing is reported); dets are the frame's
    (cls, score, x1, y1, x2, y2) boxes; states the frame's LaneStates (queue.frame_states)."""
    obs = {"cam": str(cam), "ts": ts, "view_ok": off is not None, "objects": [], "lanes": []}
    if off is None:
        return obs
    for d, r in zip(dets, unshift(dets, off)):
        if not drop_masked([r], cfg["masks"]):  # same masks as the lane counts
            continue
        ll = ground.latlon(d, off)
        if ll is None:
            continue
        u, v = (r[2] + r[4]) / 2, r[5]
        lane = next((l.id for l in cfg["lanes"] if inside(l.polygon, u, v)), None)
        obs["objects"].append({"cls": d[0], "lat": ll[0], "lon": ll[1], "lane": lane})
    obs["lanes"] = [{"lane": s.lane_id, "count": s.count, "queue": s.queue_len, "moto": s.motorcycles} for s in states]
    return obs
