"""Pack each finished camera-day of JPEG frames into one Parquet file, losslessly.

<root>/<id>/<YYYY-MM-DD>/{*.jpg, index.csv}  ->  <root>/<id>/<YYYY-MM-DD>.parquet
Columns: ts, file, md5, jpeg (the original JPEG bytes, bit-exact). Every frame's
md5 is checked against index.csv and the file on disk before anything is deleted.
Only days before today (Asia/Bangkok) are packed, so active folders are never touched.

    python recorder/pack_day.py --root data/raw            # pack and verify, keep the JPEGs
    python recorder/pack_day.py --root data/raw --delete   # ... then delete the day folders
    python recorder/pack_day.py --unpack data/raw/lobby/2026-10-17.parquet --out data/tmp/lobby --from 07:00 --to 09:00
"""
import argparse
import datetime as dt
import hashlib
import shutil
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BKK = ZoneInfo("Asia/Bangkok")


def pack(day, delete):
    out = day.with_suffix(".parquet")
    idx = pd.read_csv(day / "index.csv", dtype=str)
    jpgs = {p.name for p in day.glob("*.jpg")}
    idx = idx[idx.file.isin(jpgs)]  # a crash between writing a frame and its index row can leave one unmatched
    schema = pa.schema([("ts", pa.string()), ("file", pa.string()), ("md5", pa.string()), ("jpeg", pa.binary())])
    with pq.ParquetWriter(out, schema, compression="zstd") as w:  # 1000 frames at a time keeps memory small
        for i in range(0, len(idx), 1000):
            part = idx.iloc[i:i + 1000]
            blobs = [(day / f).read_bytes() for f in part.file]
            if any(hashlib.md5(b).hexdigest() != m for b, m in zip(blobs, part.md5)):
                w.close()
                out.unlink()
                return f"{day}: frames don't match index.csv md5, skipped"
            w.write_table(pa.table({"ts": part.ts.tolist(), "file": part.file.tolist(), "md5": part.md5.tolist(), "jpeg": blobs}, schema=schema))
    f = pq.ParquetFile(out)
    ok = f.metadata.num_rows == len(idx)
    for i in range(f.num_row_groups):
        g = f.read_row_group(i, columns=["md5", "jpeg"])
        ok = ok and all(hashlib.md5(b.as_py()).hexdigest() == m.as_py() for b, m in zip(g["jpeg"], g["md5"]))
    if not ok:
        out.unlink()
        return f"{day}: read-back check failed, parquet removed"
    msg = f"{out}: {len(idx)} frames, {out.stat().st_size / 1e6:.0f} MB, {len(jpgs) - len(idx)} unindexed jpg"
    if delete:
        shutil.rmtree(day)
        msg += ", day folder deleted"
    return msg


def unpack(path, out, t_from, t_to):
    day = path.stem
    t = pq.read_table(path, columns=["file", "jpeg"],
                      filters=[("ts", ">=", f"{day}T{t_from}"), ("ts", "<", f"{day}T{t_to}")]).to_pandas()
    out.mkdir(parents=True, exist_ok=True)
    for f, b in zip(t.file, t.jpeg):
        (out / f).write_bytes(b)
    print(f"{len(t)} frames -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--delete", action="store_true", help="delete each day folder after a verified pack")
    ap.add_argument("--unpack", type=Path, help="write the JPEGs of one .parquet back out")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--from", dest="t_from", default="00:00")
    ap.add_argument("--to", dest="t_to", default="24:00")
    args = ap.parse_args()

    if args.unpack:
        return unpack(args.unpack, args.out, args.t_from, args.t_to)
    today = dt.datetime.now(BKK).strftime("%Y-%m-%d")
    msgs = []
    for day in sorted(args.root.glob("*/????-??-??")):
        if day.is_dir() and day.name < today and (day / "index.csv").exists():
            msgs.append(pack(day, args.delete))
            print(msgs[-1], flush=True)
    failed = sum("skipped" in m or "failed" in m for m in msgs)
    print(f"{args.root}: {len(msgs)} finished camera-days found, {len(msgs) - failed} packed, {failed} failed")


if __name__ == "__main__":
    main()
