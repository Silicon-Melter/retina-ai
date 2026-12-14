"""One-off data for the 1654 showcase in the calibration UI (view B only); everything lands under data/ (gitignored).

    python -m cams.prepare_1654 [--perception ../perception]

- data/sat/1654.json|png: copied from ../map/data/sat (Esri, zoom 19)
- data/calib_frames/1654_median.jpg (median of every 10th frame, 2026-10-19 11:00-11:30) and 1654_0900.jpg (first
  frame from 09:00): from perception's packed raw data, read-only. Both are before BMA's 11:55 shift of view B.
- data/det/1654_viewB/1654.parquet: x1, x2, y2 of perception's D-FINE-X boxes on its 500 sampled view-B frames,
  moved back to the reference view by each frame's offset (frames.csv dx, dy), for the UI heatmap.
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cams import geo

CAM, DAY, SIZE = 1654, "2026-10-19", (288, 352, 3)


def frames(perception, t_from, t_to):
    tab = pq.read_table(perception / f"data/raw/{CAM}/{DAY}.parquet", columns=["jpeg"],
                        filters=[("ts", ">=", f"{DAY}T{t_from}"), ("ts", "<", f"{DAY}T{t_to}")])
    imgs = (cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in tab.column("jpeg").to_pylist())
    return [i for i in imgs if i is not None and i.shape == SIZE]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perception", type=lambda s: Path(s).resolve(), default=geo.ROOT.parent / "perception")
    perception = ap.parse_args().perception
    data = geo.ROOT / "data"
    for d in ("sat", "calib_frames", "det/1654_viewB"):
        (data / d).mkdir(parents=True, exist_ok=True)
    for ext in ("json", "png"):
        shutil.copy(geo.ROOT.parent / f"map/data/sat/{CAM}.{ext}", data / "sat" / f"{CAM}.{ext}")
    cv2.imwrite(str(data / f"calib_frames/{CAM}_0900.jpg"), frames(perception, "09:00", "09:01")[0])
    plate = frames(perception, "11:00", "11:30")[::10]
    cv2.imwrite(str(data / f"calib_frames/{CAM}_median.jpg"), np.median(np.stack(plate), axis=0).astype(np.uint8))
    det = pd.read_parquet(perception / f"data/det/dfine_x_vd_nms/{CAM}.parquet", columns=["image", "x1", "x2", "y2"])
    fr = pd.read_csv(perception / f"data/labels/{CAM}/frames.csv", usecols=["image", "dx", "dy"])
    det = det.merge(fr, on="image")
    det["x1"], det["x2"], det["y2"] = det.x1 - det.dx, det.x2 - det.dx, det.y2 - det.dy
    det[["x1", "x2", "y2"]].to_parquet(data / f"det/1654_viewB/{CAM}.parquet")
    print(f"{len(plate)} plate frames, {len(det)} boxes from {len(fr)} frames")


if __name__ == "__main__":
    main()
