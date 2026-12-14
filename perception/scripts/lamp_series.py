"""Signal lamp time series from a BMA DVMS archive channel (E4: real cycle lengths).

    python scripts/lamp_series.py "<DVMS export folder>" --channel 59 --from "2026-11-11 06:00:00" \
        --to "2026-11-11 10:00:00" --lamp green 1150,262,1185,298 --lamp red 1150,205,1185,245 \
        --step 5 --out data/e4/lamps/DS-33_59_0600.csv

Decodes only the box around the lamps (ffmpeg crop, raw RGB to memory; no frame is written) and writes one row per
kept frame: Bangkok time of the frame's stamp and, per lamp, the mean brightness (max of R, G, B) and the mean
greenness (G - R) inside its box. `cycles` turns a green lamp's series into on-intervals and cycle lengths.
"""
import argparse
import csv
import datetime as dt
import statistics
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dvms_index import BKK, ft_to_utc, payloads, window  # noqa: E402


def series(folder, channel, t0, t1, lamps, step=5):
    """[(bangkok datetime, {lamp: (brightness, greenness)})] for every step-th frame stamped in [t0, t1)."""
    # even box: ffmpeg rounds a crop of 4:2:0 video to even sizes, which would misalign every frame read after the first
    x0 = min(b[0] for b in lamps.values()) // 2 * 2
    y0 = min(b[1] for b in lamps.values()) // 2 * 2
    w = -(-(max(b[2] for b in lamps.values()) - x0) // 2) * 2
    h = -(-(max(b[3] for b in lamps.values()) - y0) // 2) * 2
    entries, pre = window(folder, channel, t0, t1)
    vf = f"select=gte(n\\,{pre})*not(mod(n-{pre}\\,{step})),crop={w}:{h}:{x0}:{y0}"
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "-", "-vf", vf,
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    err = []

    def feed():
        try:
            for payload in payloads(folder, entries):
                p.stdin.write(payload)
        except Exception as e:  # stdin still closes below, so ffmpeg ends and the read loop can't hang on a dead feeder
            err.append(e)
        finally:
            p.stdin.close()
    threading.Thread(target=feed, daemon=True).start()
    out, i = [], 0
    while True:
        buf = p.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(h, w, 3).astype(np.int16)
        row = {}
        for name, (a, b, c, d) in lamps.items():
            px = img[b - y0:d - y0, a - x0:c - x0]
            row[name] = (float(px.max(axis=2).mean()), float((px[..., 1] - px[..., 0]).mean()))
        k = pre + i * step
        if k < len(entries):
            out.append((ft_to_utc(int(entries[k]["ft"])).astimezone(BKK), row))
        i += 1
    p.wait()
    if err:
        raise err[0]
    return out


def on_intervals(ts, on, merge_s=3.0):
    """[(start, end)] of runs where on is True; gaps shorter than merge_s (a flashing lamp) are bridged."""
    runs, start, last = [], None, None
    for t, v in zip(ts, on):
        if v:
            if start is None:
                start = t
            elif last is not None and t - last > merge_s:
                runs.append((start, last))
                start = t
            last = t
        elif start is not None and last is not None and t - last > merge_s:
            runs.append((start, last))
            start, last = None, None
    if start is not None:
        runs.append((start, last))
    return runs


def otsu(x):
    """(threshold, d') splitting a greenness series into lamp off / on. A fixed threshold fails at dusk and at night
    (glare and street lights move the off level from about -5 to 20), so each hour gets its own. d' = gap between the
    two levels in pooled sd; under ~5 the hour can't be read (DS-33 06, 17 h glare)."""
    xs = np.sort(np.asarray(x, float))
    best, th = -1.0, xs[0]
    for t in np.quantile(xs, np.linspace(0.05, 0.95, 181)):
        a, b = xs[xs <= t], xs[xs > t]
        if not len(b):
            continue
        v = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if v > best:
            best, th = v, t
    a, b = xs[xs <= th], xs[xs > th]
    return float(th), float((b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2))


def cycles(runs, min_on_s=4.0):
    """Cycle lengths (s) between the starts of successive on-intervals of at least min_on_s."""
    s = [a for a, b in runs if b - a >= min_on_s]
    return [b - a for a, b in zip(s, s[1:])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--channel", type=int, required=True)
    ap.add_argument("--from", dest="t0", required=True, help="'YYYY-MM-DD HH:MM:SS' Bangkok time")
    ap.add_argument("--to", dest="t1", required=True)
    ap.add_argument("--lamp", nargs=2, action="append", metavar=("NAME", "X0,Y0,X1,Y1"), required=True)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    lamps = {n: tuple(map(int, b.split(","))) for n, b in a.lamp}
    t0, t1 = (dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=BKK) for s in (a.t0, a.t1))
    rows = series(a.folder, a.channel, t0, t1, lamps, a.step)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t"] + [f"{n}_{k}" for n in lamps for k in ("bright", "green")])
        for t, row in rows:
            wr.writerow([t.isoformat(timespec="milliseconds")] + [f"{v:.1f}" for n in lamps for v in row[n]])
    print(f"{len(rows)} frames -> {a.out}" + (f" ({rows[0][0]:%H:%M:%S}-{rows[-1][0]:%H:%M:%S})" if rows else ""))


if __name__ == "__main__":
    main()
