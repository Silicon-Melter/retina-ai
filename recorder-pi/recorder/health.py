"""Frames saved per hour for each recorded camera; flags hours under --min.

Counts only complete hours from each camera's index.csv files.

    python recorder/health.py --hours 6
    python recorder/health.py --root data/qual --hours 1 --ids lobby gate
"""
import argparse
import datetime as dt
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

BKK = ZoneInfo("Asia/Bangkok")


def hourly(cam_dir, since, until):
    by_day = {p.parent.name: p for p in cam_dir.glob("*/index.csv")}
    by_day.update({p.stem: p for p in cam_dir.glob("*.parquet")})  # a packed day (pack_day.py) wins over its folder
    days = [by_day[d] for d in sorted(by_day)[-3:]]
    if not days:
        return pd.Series(dtype=int)
    ts = pd.concat([pd.read_parquet(f, columns=["ts"]) if f.suffix == ".parquet" else pd.read_csv(f, usecols=["ts"]) for f in days]).ts
    ts = pd.to_datetime(ts, format="ISO8601").dt.tz_convert(BKK)
    ts = ts[(ts >= since) & (ts < until)]
    return ts.dt.floor("h").value_counts()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--ids", nargs="*", help="camera names (default: every folder under --root)")
    ap.add_argument("--hours", type=int, default=6, help="complete hours to show")
    ap.add_argument("--min", type=int, default=3000, help="frames an hour needed")
    ap.add_argument("--running", action="store_true", help="only cameras whose record@ service is running")
    args = ap.parse_args()

    until = dt.datetime.now(BKK).replace(minute=0, second=0, microsecond=0)
    since = until - dt.timedelta(hours=args.hours)
    hours = pd.date_range(since, until, freq="h", inclusive="left")
    ids = args.ids or sorted(p.name for p in args.root.iterdir() if p.is_dir())
    if args.running:
        units = subprocess.run(["systemctl", "--user", "list-units", "record@*", "--no-legend", "--plain"],
                               capture_output=True, text=True).stdout.split()
        live = {u.removeprefix("record@").removesuffix(".service") for u in units if u.startswith("record@")}
        ids = [i for i in ids if i in live]
    table = pd.DataFrame({i: hourly(args.root / i, since, until).reindex(hours, fill_value=0) for i in ids}).T
    table.columns = [h.strftime("%d %H:00") for h in hours]
    low = table.min(axis=1) < args.min
    table["ok"] = ["LOW" if x else "ok" for x in low]
    print(table.to_string())
    print(f"\n{(~low).sum()}/{len(table)} cameras at >= {args.min} frames in every hour")


if __name__ == "__main__":
    main()
