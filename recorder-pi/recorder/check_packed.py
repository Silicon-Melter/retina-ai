"""Read-only check of packed camera-days (from pack_day.py). Changes nothing.

For every <root>/<id>/<date>.parquet of the given date: recompute each frame's md5
from the stored JPEG bytes, check it against the md5 column, and that every JPEG
decodes header-wise (starts with FFD8). Also lists day folders older than today
that were left unpacked.

    python recorder/check_packed.py --date 2026-10-18
"""
import argparse
import datetime as dt
import hashlib
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq

BKK = ZoneInfo("Asia/Bangkok")


def check(path):
    f = pq.ParquetFile(path)
    rows = bad_md5 = bad_jpeg = 0
    first = last = None
    for i in range(f.num_row_groups):
        g = f.read_row_group(i, columns=["ts", "md5", "jpeg"])
        for ts, m, b in zip(g["ts"], g["md5"], g["jpeg"]):
            b = b.as_py()
            rows += 1
            bad_md5 += hashlib.md5(b).hexdigest() != m.as_py()
            bad_jpeg += b[:2] != b"\xff\xd8"
            first = first or ts.as_py()
            last = ts.as_py()
    return rows, bad_md5, bad_jpeg, first, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--date", default=(dt.datetime.now(BKK) - dt.timedelta(days=1)).strftime("%Y-%m-%d"))
    args = ap.parse_args()

    today = dt.datetime.now(BKK).strftime("%Y-%m-%d")
    files = sorted(args.root.glob(f"*/{args.date}.parquet"))
    problems = 0
    for p in files:
        rows, bad_md5, bad_jpeg, first, last = check(p)
        ok = rows > 0 and bad_md5 == 0 and bad_jpeg == 0
        problems += not ok
        print(f"{'OK ' if ok else 'BAD'} {p}  frames={rows} md5_mismatch={bad_md5} not_jpeg={bad_jpeg} "
              f"first={first} last={last} size={p.stat().st_size / 1e6:.0f}MB")
    left = sorted(d for d in args.root.glob("*/????-??-??") if d.is_dir() and d.name < today)
    for d in left:
        print(f"UNPACKED {d}")
    print(f"\n{len(files)} packed files for {args.date}, {problems} bad, {len(left)} old day folders left unpacked")


if __name__ == "__main__":
    main()
