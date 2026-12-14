"""Lens term of a calibration: the k1 (cams.geo.undistort) under which its points and lines fit a plane best.

    python -m cams.lens --cam 9001 [--write]

A wide lens bends straight lines, most at the frame edges, so a homography alone cannot fit items there. For each k1 of
a grid this fits the homography on the straightened pixels and takes the RMS of the items' ground errors; lines parked
under `unused_lines` (left out before a lens term existed) count again. --write stores the best k1 in calib/<cam>.yaml
and moves those lines back.
"""
import argparse

import numpy as np

from cams import geo

GRID = np.round(np.arange(-0.8, 0.001, 0.02), 2)


def rms(calib, k1):
    """(RMS ground error in m of all items, per-item errors) with lens term k1; (inf, None) when the fit fails."""
    c = {**calib, "k1": k1}
    points, lines = geo.straight(c)
    try:
        H = geo.fit_full(points, lines, c["origin"]) if lines else geo.fit_oriented(points, c["origin"])
        errs = sum(geo.item_errors(points, lines, c["origin"], H), [])
    except ValueError:
        return np.inf, None
    if H is None or any(e is None for e in errs):
        return np.inf, None
    return float(np.sqrt(np.mean(np.square(errs)))), errs


def best_k1(calib):
    return float(min(GRID, key=lambda k: rms(calib, float(k))[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cam", type=int, required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    calib = geo.load(a.cam)
    calib["lines"] = (calib.get("lines") or []) + calib.pop("unused_lines", [])
    for k in GRID[::5]:
        r, errs = rms(calib, float(k))
        print(f"k1 {k:5.2f}: RMS {r:6.2f} m  items {np.round(errs, 2) if errs else ''}")
    k = best_k1(calib)
    r, errs = rms(calib, k)
    print(f"best k1 {k:.2f}: RMS {r:.2f} m, items {np.round(errs, 2)}")
    if a.write:
        calib["k1"] = k
        geo.save(calib)
        print(f"calib/{a.cam}.yaml: k1 = {k}")


if __name__ == "__main__":
    main()
