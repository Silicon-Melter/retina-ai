"""The detector and the queue logic on one public photo, so the pipeline can be tried without footage of your own.

    python scripts/example_photo.py     # examples/bangkok.jpg -> data/example/bangkok.jpg; prints one LaneState per lane

The photo is not from a project camera, and its lane file (examples/bangkok.yaml) is drawn by hand with a rough
ground scale: this shows what the pipeline does, not how accurate it is (that is docs/RESULTS.md at the repo root).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perception.detect import Detector  # noqa: E402
from perception.lanes import inside, load  # noqa: E402
from perception.queue import lane_states  # noqa: E402

COLORS = [(60, 200, 255), (80, 220, 120), (255, 170, 60), (220, 110, 255)]  # BGR, one per lane
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img, text, org, color, scale=0.6):
    (w, h), _ = cv2.getTextSize(text, FONT, scale, 2)
    cv2.rectangle(img, (org[0] - 5, org[1] - h - 7), (org[0] + w + 5, org[1] + 7), (20, 20, 20), -1)
    cv2.putText(img, text, org, FONT, scale, color, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dfine_x")
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=ROOT / "data/example/bangkok.jpg")
    args = ap.parse_args()

    cfg = load("bangkok", ROOT / "examples")
    img = cv2.imread(str(ROOT / "examples/bangkok.jpg"))
    dets = Detector(args.model)([img], args.thresh)[0]
    states = lane_states(dets, cfg, "example")

    out = img.copy()
    for lane, color in zip(cfg["lanes"], COLORS):  # lane areas, lightly tinted
        tint = out.copy()
        cv2.fillPoly(tint, [np.round(lane.polygon).astype(np.int32)], color)
        out = cv2.addWeighted(tint, 0.18, out, 0.82, 0)
    for cls, _, x1, y1, x2, y2 in dets:
        lane = next((i for i, l in enumerate(cfg["lanes"]) if inside(l.polygon, (x1 + x2) / 2, y2)), None)
        color = (170, 170, 170) if lane is None else COLORS[lane]  # grey: outside every lane
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 1 if lane is None else 2, cv2.LINE_AA)
    for lane, color in zip(cfg["lanes"], COLORS):
        cv2.polylines(out, [np.round(lane.polygon).astype(np.int32)], True, color, 2, cv2.LINE_AA)
        a, b = np.round(lane.stop_line).astype(int)
        cv2.line(out, tuple(a), tuple(b), (0, 0, 255), 3, cv2.LINE_AA)
    for i, (s, color) in enumerate(zip(states, COLORS)):
        print(s.model_dump_json())
        label(out, f"lane {s.lane_id}: {s.count} vehicles, queue {s.queue_len} ({s.motorcycles} motorcycles)",
              (24, 44 + 38 * i), color)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(args.out)


if __name__ == "__main__":
    main()
