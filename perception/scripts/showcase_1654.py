"""Showcase MP4 for camera 1654: camera with vehicle masks, a satellite map with one dot per vehicle, queue bars.

    python scripts/showcase_1654.py --day 2026-10-19 --from 17:20 --to 17:35 [--fps 5 --stills 3]
Reads data/raw/1654; writes data/demo/1654_showcase_<day>_<HHMM>.mp4 (GPU: D-FINE-X + SAM 2.1). Needs ../planner.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLANNER = Path(__file__).resolve().parents[2] / "planner"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PLANNER))
from cams import geo  # noqa: E402
from perception import lanes  # noqa: E402
from perception.frames import read_frames  # noqa: E402
from perception.queue import frame_states  # noqa: E402
from perception.segment import mask_box, mask_dedupe  # noqa: E402
from perception.view import View  # noqa: E402

BGR = {"car": (80, 200, 60), "motorcycle": (0, 140, 255), "bus": (230, 120, 30), "truck": (200, 40, 200)}  # as draw_seg.py
SCALE = 3
MIN_V = 135  # reference-frame v above which the ground homography is trusted (farther is too shallow)
CAM_WH, SAT_S, W, H_OUT, STRIP = (1024, 576), 576, 1600, 800, 224


def sat_xy(calib, H, meta, u, v):
    """Satellite pixel (x, y) of calibration-frame pixel (u, v) through the ground homography."""
    lat, lon = geo.image_to_latlon(calib, H, u, v)
    x, y = geo.latlon_to_sat(meta, lat, lon)
    return float(x), float(y)


def sat_crop(meta_wh, pts, min_side=300):
    """(x0, y0, side) of a square crop holding all pts (Nx2 sat px) with 20% margin, kept inside the (w, h) image."""
    w, h = meta_wh
    pts = np.asarray(pts, float)
    lo, hi = pts.min(0), pts.max(0)
    side = min(int(round(max(min_side, 1.2 * (hi - lo).max()))), w, h)
    cx, cy = (lo + hi) / 2
    x0 = int(round(min(max(cx - side / 2, 0), w - side)))
    y0 = int(round(min(max(cy - side / 2, 0), h - side)))
    return x0, y0, side


def compose(cam_bgr, sat_bgr, strip_lines, bars):
    """1600x800 canvas: camera 1024x576 top-left, map 576x576 top-right, dark strip with text lines and bars below."""
    c = np.zeros((H_OUT, W, 3), np.uint8)
    c[:576, :1024] = cv2.resize(cam_bgr, CAM_WH, interpolation=cv2.INTER_CUBIC)
    c[:576, 1024:] = cv2.resize(sat_bgr, (SAT_S, SAT_S), interpolation=cv2.INTER_AREA)
    c[576:] = (30, 30, 30)
    for i, t in enumerate(strip_lines):
        cv2.putText(c, t, (24, 576 + 44 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 1, cv2.LINE_AA)
    for i, (label, val, vmax) in enumerate(bars):
        y = 576 + 40 + 44 * i
        cv2.putText(c, label, (W // 2 + 20, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 1, cv2.LINE_AA)
        n = int(round(300 * min(max(val / vmax, 0), 1)))
        cv2.rectangle(c, (W // 2 + 260, y), (W // 2 + 260 + n, y + 28), (60, 180, 255), -1)
        cv2.putText(c, str(val), (W // 2 + 260 + n + 10, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 1, cv2.LINE_AA)
    return c


def cam_panel(img, cfg, off, dets, masks):
    """Frame at 3x with SAM masks (alpha 0.45, darker outline, small on top) and thin lane outlines."""
    big = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    layer, outlines = big.copy(), []
    for d, m in sorted(zip(dets, masks), key=lambda t: t[1].sum(), reverse=True):
        mb = cv2.resize(m.astype(np.uint8) * 255, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR) > 127
        layer[mb] = BGR[d[0]]
        outlines.append((cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], BGR[d[0]]))
    big = cv2.addWeighted(layer, 0.45, big, 0.55, 0)
    for cs, col in outlines:
        cv2.drawContours(big, cs, -1, tuple(int(v * 0.6) for v in col), 1, cv2.LINE_AA)
    for lane in cfg["lanes"]:
        cv2.polylines(big, [np.round((lane.polygon + np.array(off)) * SCALE).astype(np.int32)], True, (0, 255, 255), 1)
    return big


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-10-19")
    ap.add_argument("--from", dest="t_from", default="17:20")
    ap.add_argument("--to", dest="t_to", default="17:35")
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--model", default="dfine_x_vd")
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--seg", default="sam2.1_large")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stills", type=int, default=0, help="write the first N composed frames as PNGs instead of a video")
    args = ap.parse_args()
    out = args.out or Path("data/demo") / f"1654_showcase_{args.day}_{args.t_from.replace(':', '')}.mp4"

    from perception.detect import Detector
    from perception.segment import Segmenter
    cfg = lanes.load("1654")
    view = View.from_cfg(cfg)
    calib = geo.load(1654)
    H = geo.homography(calib)
    sat_png = PLANNER / calib["satellite"]
    meta = json.loads(sat_png.read_text())
    sat = cv2.imread(str(sat_png.with_suffix(".png")))
    co = view.offset(cv2.imread(str(PLANNER / calib["frame_ref"])))
    co = co or (0.0, 0.0)
    print("calibration frame offset", co)
    cal = lambda p, off: (p[0] - off[0] + co[0], p[1] - off[1] + co[1])  # noqa: E731  frame px -> calibration px
    poly_sat = [np.array([sat_xy(calib, H, meta, *(p + co)) for p in lane.polygon]) for lane in cfg["lanes"]]
    x0, y0, side = sat_crop((sat.shape[1], sat.shape[0]), np.vstack(poly_sat))
    base = cv2.resize(sat[y0:y0 + side, x0:x0 + side], (SAT_S, SAT_S), interpolation=cv2.INTER_AREA)
    to_out = lambda x, y: ((x - x0) * SAT_S / side, (y - y0) * SAT_S / side)  # noqa: E731
    for poly in poly_sat:
        pts = np.round([to_out(*p) for p in poly]).astype(np.int32)
        cv2.polylines(base, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)
    detector, segmenter = Detector(args.model), Segmenter(args.seg)

    writer, n = None, 0
    for ts, _, img in read_frames("1654", args.day, args.t_from, args.t_to):
        off = view.offset(img)
        if off is None:
            continue
        dets = detector([img], thresh=args.thresh)[0]
        states = frame_states(dets, cfg, off, ts)  # queues from the raw dets, as the live service
        masks = segmenter.masks(img, [d[2:] for d in dets])
        dets, masks = mask_dedupe(dets, masks)
        sat_img = base.copy()
        for d, m in zip(dets, masks):
            b = mask_box(m) or d[2:]
            u, v = cal(((b[0] + b[2]) / 2, b[3]), off)
            if v - co[1] < MIN_V:  # reference v
                continue
            x, y = to_out(*sat_xy(calib, H, meta, u, v))
            if 0 <= x < SAT_S and 0 <= y < SAT_S:
                p = (int(round(x)), int(round(y)))
                cv2.circle(sat_img, p, 6, BGR[d[0]], -1, cv2.LINE_AA)
                cv2.circle(sat_img, p, 6, (30, 30, 30), 1, cv2.LINE_AA)
        strip = [f"Pradiphat junction, BMA camera 1654   {ts[:19].replace('T', ' ')}", "masks: SAM 2.1 on D-FINE-X boxes",
                 "queues: D-FINE-X (live pipeline)", "map: hand calibration 2026-11-04", "frames stay on this PC (PDPA)"]
        bars = [(f"lane {s.lane_id}  queue", s.queue_len, 15) for s in states]
        frame = compose(cam_panel(img, cfg, off, dets, masks), sat_img, strip, bars)
        if args.stills:
            Path("data/demo").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(f"data/demo/showcase_{n}.png", frame)
            n += 1
            if n >= args.stills:
                return
            continue
        if writer is None:
            out.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H_OUT))
        writer.write(frame)
        n += 1
    if writer:
        writer.release()
    print(f"{n} frames -> {out}")


if __name__ == "__main__":
    main()
