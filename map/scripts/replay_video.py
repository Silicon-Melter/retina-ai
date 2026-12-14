"""Side-by-side mp4: camera frame with boxes (left half of run.py's PNG) | SUMO screenshot (replay_sumo.py --shots)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--cam", default="1654")
ap.add_argument("--run-dir", required=True, help="run.py output dir with <stem>.png + <stem>.geojson")
ap.add_argument("--shots", default="data/sumo/shots")
ap.add_argument("--out", default="data/sumo/1654_replay.mp4")
ap.add_argument("--fps", type=float, default=5, help="5 = 5x speed for ~1 fps frames")
a = ap.parse_args()

W, H = yaml.safe_load(open(f"calib/{a.cam}.yaml"))["frame"]
stems = sorted(p.stem for p in Path(a.shots).glob("*.png") if (Path(a.run_dir) / p.name).exists())
writer = None
for s in stems:
    run = cv2.imread(str(Path(a.run_dir) / f"{s}.png"))
    h = run.shape[0]
    left = run[:, :round(h * W / H)]  # camera half (run.py upscales the frame and puts the satellite on the right)
    shot = cv2.imread(str(Path(a.shots) / f"{s}.png"))
    right = cv2.resize(shot, (round(shot.shape[1] * h / shot.shape[0]), h), interpolation=cv2.INTER_AREA)
    img = np.hstack([left, right])
    feats = json.load(open(Path(a.run_dir) / f"{s}.geojson"))["features"]
    ts = feats[0]["properties"]["ts"] if feats else s
    bar = f"{ts[:23].replace('T', ' ')}   {len(feats)} detections   {a.fps:g}x speed"
    cv2.rectangle(img, (0, h - 34), (img.shape[1], h), (0, 0, 0), -1)
    cv2.putText(img, bar, (10, h - 10), 0, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "SUMO net (c) OpenStreetMap contributors", (left.shape[1] + 10, h - 10), 0, 0.55,
                (200, 200, 200), 1, cv2.LINE_AA)
    if writer is None:
        writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (img.shape[1], h))
    writer.write(img)
writer.release()
print(f"{a.out}: {len(stems)} frames at {a.fps:g} fps")
