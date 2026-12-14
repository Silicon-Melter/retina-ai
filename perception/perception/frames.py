"""Read decoded frames straight from the packed camera-day Parquet files (one row per frame: ts, file, md5, jpeg)."""
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

RAW = Path("data/raw")


def read_frames(cam, day, t_from="00:00", t_to="24:00", root=RAW):
    """Yield (ts, file, bgr) for one camera-day, frames with t_from <= time < t_to (HH:MM, Bangkok)."""
    t = pq.read_table(Path(root) / str(cam) / f"{day}.parquet", columns=["ts", "file", "jpeg"],
                      filters=[("ts", ">=", f"{day}T{t_from}"), ("ts", "<", f"{day}T{t_to}")])
    for ts, f, b in zip(t["ts"].to_pylist(), t["file"].to_pylist(), t["jpeg"].to_pylist()):
        yield ts, f, cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def index(cam, root=RAW):
    """ts and file of every packed frame of a camera, all days (no image bytes read)."""
    import pandas as pd
    parts = []
    for p in sorted((Path(root) / str(cam)).glob("????-??-??.parquet")):
        d = pq.read_table(p, columns=["ts", "file"]).to_pandas()
        d["day"] = p.stem
        parts.append(d)
    return pd.concat(parts, ignore_index=True)
