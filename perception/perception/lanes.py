"""Lane file lanes/<cam>.yaml: lane polygons and stop lines in image px, image->metres homography, masks."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class Lane:
    id: str
    polygon: np.ndarray  # (N, 2) float32, image px
    stop_line: np.ndarray  # (2, 2) image px


def load(cam, root="lanes"):
    c = yaml.safe_load((Path(root) / f"{cam}.yaml").read_text())
    c["H"] = np.array(c["H"], float)
    c["lanes"] = [Lane(l["id"], np.array(l["polygon"], np.float32), np.array(l["stop_line"], float)) for l in c["lanes"]]
    return c


def to_m(H, u, v):
    p = H @ np.array([u, v, 1.0])
    return p[:2] / p[2]


def inside(poly, u, v):
    return cv2.pointPolygonTest(poly, (float(u), float(v)), False) >= 0


def drop_masked(dets, masks):
    """Drop (cls, score, x1, y1, x2, y2) detections whose bottom-centre is inside a mask box."""
    return [d for d in dets
            if not any(m[0] <= (d[2] + d[4]) / 2 <= m[2] and m[1] <= d[5] <= m[3] for m in masks)]


def draw(img, cfg, scale=1, off=(0, 0)):
    """Lane outlines, ids and stop lines on a copy of img (moved by the frame's view offset), upscaled by scale."""
    out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    off = np.array(off)
    for lane in cfg["lanes"]:
        cv2.polylines(out, [np.round((lane.polygon + off) * scale).astype(np.int32)], True, (0, 255, 255), 1)
        a, b = np.round((lane.stop_line + off) * scale).astype(int)
        cv2.line(out, tuple(a), tuple(b), (0, 0, 255), 1)
        u, v = np.round((lane.polygon[:2].mean(0) + off) * scale).astype(int)
        cv2.putText(out, lane.id, (u - 4 * scale, v + 8 * scale), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (0, 255, 255), 1)
    return out


def lane_mask(img, cfg, off=(0, 0), margin=12):
    """Copy of img with everything outside the lane polygons (moved by the frame's view offset, each grown by margin px)
    filled mid-grey. Frame content sits at reference coords + off (view.unshift subtracts it), so polygons move by +off."""
    keep = np.zeros(img.shape[:2], np.uint8)
    for lane in cfg["lanes"]:
        cv2.fillPoly(keep, [np.round(lane.polygon + np.array(off)).astype(np.int32)], 255)
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)))
    out = img.copy()
    out[keep == 0] = 114
    return out
