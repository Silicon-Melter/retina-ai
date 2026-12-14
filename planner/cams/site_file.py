"""Site file for the privacy edge (perception scripts/edge.py): a field camera's calibration as one small YAML,
so the edge device needs neither this repo nor map.

    python -m cams.site_file --cam 9001 --out ../perception/lanes/9001.yaml

Keys: camera, frame [w, h], origin [lat, lon], H (image px -> metres east, north of origin; w > 0 on the visible
ground), far_m (positions farther from origin are dropped), and the lane-file keys the edge reads, empty (lanes,
masks, gap_m). An existing file's masks are kept: they are added by hand after looking at the first frames.
"""
import argparse
from pathlib import Path

import yaml

from cams import geo


def site_file(calib, masks=()):
    H = geo.homography(calib)
    return {"camera": calib["camera"], "frame": list(calib["frame"]), "origin": [float(v) for v in calib["origin"]],
            "H": [[float(v) for v in row] for row in H], "k1": float(calib.get("k1") or 0.0),
            "far_m": float(calib.get("far_m", geo.FAR_M)),
            "gap_m": 5, "lanes": [], "masks": [list(m) for m in masks]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cam", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    old = yaml.safe_load(a.out.read_text()) if a.out.exists() else {}
    doc = site_file(geo.load(a.cam), old.get("masks", []))
    head = (f"# Site file of field camera {a.cam}, written by planner cams.site_file from calib/{a.cam}.yaml.\n"
            "# H: image px -> metres east, north of origin, after the lens term k1 (planner cams.geo.undistort; 0 = none).\n"
            "# masks: [u1, v1, u2, v2] boxes whose detections are dropped.\n")
    a.out.write_text(head + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None))
    print(a.out)


if __name__ == "__main__":
    main()
