"""Vehicle boxes for a window of a BMA DVMS archive channel (E4 counts). No frame is written.

    python scripts/archive_detect.py "<DVMS export folder>" --channel 17 --from "2026-11-11 08:00:00" \
        --to "2026-11-11 08:15:00" --step 2 --out data/e4/det/PP-03_17_0800.parquet

Decodes every step-th frame of the window into memory (ffmpeg, BGR), runs the detector (default D-FINE-X, score >= 0.2,
deduped) and writes one row per box: frame (window index), t (Bangkok time of the frame's stamp), cls, score, x1, y1,
x2, y2 in full-frame pixels.
"""
import argparse
import datetime as dt
import os
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dvms_index import BKK, _files, ft_to_utc, payloads, window  # noqa: E402
from perception.detect import Detector  # noqa: E402


def frames(folder, channel, t0, t1, step):
    """Yield (window index, bangkok datetime, BGR image) for every step-th frame stamped in [t0, t1)."""
    entries, pre = window(folder, channel, t0, t1)
    with open(os.path.join(folder, _files(folder)[int(entries[0]["file"])]), "rb") as f:
        f.seek(int(entries[0]["off"]) + 12)
        w, h = struct.unpack_from("<HH", f.read(64), 0x28)  # frame size in the record header
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "-", "-vf",
                          f"select=gte(n\\,{pre})*not(mod(n-{pre}\\,{step}))", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    err = []

    def feed():
        try:
            for payload in payloads(folder, entries):
                p.stdin.write(payload)
        except Exception as e:  # stdin still closes, so ffmpeg ends instead of waiting forever
            err.append(e)
        finally:
            p.stdin.close()
    threading.Thread(target=feed, daemon=True).start()
    i = 0
    while True:
        buf = p.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        k = pre + i * step
        if k < len(entries):
            yield k - pre, ft_to_utc(int(entries[k]["ft"])).astimezone(BKK), np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        i += 1
    p.wait()
    if err:
        raise err[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--channel", type=int, required=True)
    ap.add_argument("--from", dest="t0", required=True, help="'YYYY-MM-DD HH:MM:SS' Bangkok time")
    ap.add_argument("--to", dest="t1", required=True)
    ap.add_argument("--step", type=int, default=2, help="keep every step-th frame (channels run ~10-14 fps)")
    ap.add_argument("--model", default="dfine_x")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0, t1 = (dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=BKK) for s in (a.t0, a.t1))
    det, rows, batch = Detector(a.model), [], []

    def flush():
        if not batch:
            return
        for (k, t, _), boxes in zip(batch, det([im for _, _, im in batch])):
            rows.extend((k, t.isoformat(timespec="milliseconds"), *b) for b in boxes)
        batch.clear()
    n = 0
    for item in frames(a.folder, a.channel, t0, t1, a.step):
        batch.append(item)
        n += 1
        if len(batch) == a.batch:
            flush()
    flush()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["frame", "t", "cls", "score", "x1", "y1", "x2", "y2"]).to_parquet(a.out, index=False)
    print(f"{n} frames, {len(rows)} boxes -> {a.out}")


if __name__ == "__main__":
    main()
