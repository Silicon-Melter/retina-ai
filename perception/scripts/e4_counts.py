"""E4 counts at the lines of docs/e4/count_lines.yaml: detection jobs, hand-count clips, counter counts, and the two
compared. The lines, their SUMO edges and the hand counts are edited in the E4 UI (scripts/e4_ui.py).

    python scripts/e4_counts.py jobs | bash   # archive_detect.py for every (site, channel, day, window) not yet done
    python scripts/e4_counts.py clips         # hand-count clips of hand_day + rows in handcounts.csv
    python scripts/e4_counts.py count         # data/e4/det/<site>_<ch>_<day>_<HHMM>.parquet -> data/e4/counts.csv,
                                              # coverage.csv (seconds of each window with frames)
    python scripts/e4_counts.py compare       # + data/e4/handcount/handcounts.csv -> data/e4/handcount/compare.md
    python scripts/e4_counts.py targets       # -> data/e4/targets.csv, the SUMO calibration targets (planner
                                              # sim.calibrate): per mapped edge, day and window, 15-min counts

clips: the first hand_min minutes of each hand window per (site, channel) as data/e4/handcount/<site>_<ch>_<HHMM>.mp4
(real speed, 1280 px wide; the UI draws the lines) and a row per (line, window, direction) in handcounts.csv:
motorcycles and other vehicles crossing the line in that direction. Clips are footage: they stay under data/ (PDPA)
and are never uploaded.
"""
import argparse
import datetime as dt
import os
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dvms_index import BKK, ft_to_utc, payloads, window  # noqa: E402
from perception.count import crossings, track  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "docs/e4/count_lines.yaml"
OUT = ROOT / "data/e4"
WIDTH = 1280
MOUNTS = os.environ.get("ARCHIVE_MOUNTS", "/media/archive")  # folder holding the mounted archive drives
GAP_S = 0.5  # a frame gap longer than this counts as uncovered time
MIN_COVER_S = 720  # E4b rule: a window with less coverage is dropped, the rest are scaled to the full window


def when(day, w, minutes):
    t0 = dt.datetime.strptime(f"{day} {w}", "%Y-%m-%d %H:%M").replace(tzinfo=BKK)
    return t0, t0 + dt.timedelta(minutes=minutes)


def folder(cfg, site, day, w):
    """The archive folder holding site's day at window w: '<site> DD-MM-YY' (Thai year), or one of its time-range
    splits '<site> DD-MM-YY HH.MM-HH.MM', on whichever drive mount has the site's dir."""
    d = dt.date.fromisoformat(day)
    stem = f"{site} {d.day:02d}-{d.month:02d}-{(d.year + 543) % 100:02d}"
    hits = [p for p in Path(MOUNTS).glob(f"*/{cfg['sites'][site]['dir']}/{stem}*") if p.is_dir()]
    for p in hits:
        rest = p.name[len(stem):].strip()
        if not rest:
            return p
        lo, hi = (x.replace(".", ":") for x in rest.split("-"))
        if lo <= w < hi.replace("24:00", "99"):
            return p
    raise FileNotFoundError(f"no archive folder for {site} {day} {w} under {MOUNTS}")


def det_path(site, ch, day, w):
    return OUT / f"det/{site}_{ch}_{day}_{w.replace(':', '')}.parquet"


def clip(folder, channel, t0, t1, out):
    """Window [t0, t1) as an H.264 MP4 at the channel's real frame rate."""
    entries, pre = window(folder, channel, t0, t1)
    fps = (len(entries) - pre - 1) / ((int(entries[-1]["ft"]) - int(entries[pre]["ft"])) / 1e7)
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-r", f"{fps:.3f}", "-f", "h264", "-i", "-",
                          "-vf", f"select=gte(n\\,{pre}),setpts=N/({fps:.3f}*TB),scale={WIDTH}:-2",
                          "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-r", f"{fps:.3f}", str(out)],
                         stdin=subprocess.PIPE)

    def feed():
        try:
            for payload in payloads(folder, entries):
                p.stdin.write(payload)
        finally:
            p.stdin.close()
    th = threading.Thread(target=feed)
    th.start()
    th.join()
    p.wait()
    return fps


def targets(cfg, hand):
    """Counts per mapped SUMO edge, day and window (motorcycles, others per window_min), corrected by hand / counter per
    line and class on the hand-counted minutes (pooled per class for lines without hand counts; 1 with none at all),
    windows under MIN_COVER_S dropped and the rest scaled to the full window. Several lines on one edge: the line whose
    flow lies closest to it (auto distance_m) is used; ties are averaged."""
    df = pd.read_csv(OUT / "counts.csv")
    cov = pd.read_csv(OUT / "coverage.csv")
    df["cls"] = df.cls.map({"motorcycle": "motorcycles", "other": "others"})
    sheet = hand / "handcounts.csv"
    hc = pd.read_csv(sheet).dropna(subset=["motorcycles", "other_vehicles"]) if sheet.exists() else pd.DataFrame()
    ratio, pooled = {}, {}
    if len(hc):
        hc = hc.rename(columns={"other_vehicles": "others"})
        early = df[(df.day == cfg["hand_day"]) & (df.s < cfg["hand_min"] * 60)]
        for cls in ("motorcycles", "others"):
            c = early[early.cls == cls].groupby(["line", "window", "direction"]).size()
            h = hc.set_index(["line", "window", "direction"])[cls]
            c = c.reindex(h.index, fill_value=0)
            per = pd.DataFrame({"h": h, "c": c}).groupby(level=["line", "direction"]).sum()
            for (ln, d), r in per.iterrows():
                if r.c:
                    ratio[(ln, d, cls)] = r.h / r.c
            pooled[cls] = per.h.sum() / per.c.sum() if per.c.sum() else 1.0
    rows = []
    for k, ln in cfg["lines"].items():
        for d, m in ln["directions"].items():
            if not m.get("sumo_edge") or m.get("auto", {}).get("confidence") == "low":
                continue  # E4b rule: low-confidence automatic mappings are reported, not calibrated or scored
            for day in cfg["days"]:
                for w in cfg["windows"]:
                    c = cov[(cov.site == ln["site"]) & (cov.channel == ln["channel"]) & (cov.day == day) & (cov.window == w)]
                    if c.empty or c.covered_s.iloc[0] < MIN_COVER_S:
                        continue
                    scale = cfg["window_min"] * 60 / c.covered_s.iloc[0]
                    sub = df[(df.line == k) & (df.day == day) & (df.window == w) & (df.direction == d)]
                    row = {"edge": m["sumo_edge"], "line": k, "direction": d, "day": day, "window": w,
                           "distance_m": m.get("auto", {}).get("distance_m", 0)}
                    for cls in ("motorcycles", "others"):
                        f = ratio.get((k, d, cls), pooled.get(cls, 1.0))
                        row[cls] = round(int((sub.cls == cls).sum()) * scale * f, 1)
                        row[f"{cls}_factor"] = round(f, 3)
                    rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):  # several lines on one edge: the one whose flow lies closest to the edge measures it (E4b, 2026-11-27)
        best = out.groupby("edge").distance_m.transform("min")
        out = out[out.distance_m == best]
        out = out.groupby(["edge", "day", "window"], as_index=False).agg(
            motorcycles=("motorcycles", "mean"), others=("others", "mean"), lines=("line", lambda x: " ".join(sorted(set(x)))),
            motorcycles_factor=("motorcycles_factor", "mean"), others_factor=("others_factor", "mean"))
    out.to_csv(OUT / "targets.csv", index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("jobs", "clips", "count", "compare", "targets"))
    a = ap.parse_args()
    cfg = yaml.safe_load(LINES.read_text())
    hand = OUT / "handcount"
    cams = [(site, ch) for site, s in cfg["sites"].items() for ch in s["channels"]]

    if a.cmd == "jobs":
        for site, ch in cams:
            for day in cfg["days"]:
                for w in cfg["windows"]:
                    out = det_path(site, ch, day, w)
                    if not out.exists():
                        t0, t1 = when(day, w, cfg["window_min"])
                        print(f'python scripts/archive_detect.py "{folder(cfg, site, day, w)}" --channel {ch} '
                              f'--from "{t0:%Y-%m-%d %H:%M:%S}" --to "{t1:%Y-%m-%d %H:%M:%S}" --out {out}')
        return

    if a.cmd == "clips":
        hand.mkdir(parents=True, exist_ok=True)
        day = cfg["hand_day"]
        for site, ch in cams:
            for w in cfg["hand_windows"]:
                out = hand / f"{site}_{ch}_{w.replace(':', '')}.mp4"
                if not out.exists():
                    fps = clip(str(folder(cfg, site, day, w)), ch, *when(day, w, cfg["hand_min"]), out)
                    print(f"{out} ({fps:.1f} fps)")
        sheet = hand / "handcounts.csv"
        rows = pd.read_csv(sheet) if sheet.exists() else pd.DataFrame(
            columns=["line", "window", "direction", "motorcycles", "other_vehicles", "counter_person", "notes"])
        new = [{"line": k, "window": w, "direction": d} for k, ln in cfg["lines"].items()
               for w in cfg["hand_windows"] for d in ln["directions"]]
        rows = pd.concat([rows, pd.DataFrame(new)]).drop_duplicates(["line", "window", "direction"], keep="first")
        rows.to_csv(sheet, index=False)
        return

    if a.cmd == "count":
        out = []
        for k, ln in cfg["lines"].items():
            for day in cfg["days"]:
                for w in cfg["windows"]:
                    f = det_path(ln["site"], ln["channel"], day, w)
                    if not f.exists():
                        print(f"missing {f}")
                        continue
                    t0, _ = when(day, w, 0)
                    for _, t, cls, d in crossings(track(pd.read_parquet(f)), ln["line"]):
                        out.append((k, day, w, d, "motorcycle" if cls == "motorcycle" else "other",
                                    (dt.datetime.fromisoformat(t) - t0).total_seconds()))
        df = pd.DataFrame(out, columns=["line", "day", "window", "direction", "cls", "s"])
        df.to_csv(OUT / "counts.csv", index=False)
        cov = []  # seconds of the window with frames: PN-10 ch 30 loses up to 581 s to stamp gaps
        for site, ch in cams:
            for day in cfg["days"]:
                for w in cfg["windows"]:
                    f = det_path(site, ch, day, w)
                    if f.exists():
                        t = pd.to_datetime(pd.read_parquet(f, columns=["t"]).t.drop_duplicates()).sort_values()
                        gaps = t.diff().dt.total_seconds()
                        lost = gaps[gaps > GAP_S].sum() + (t.iloc[0] - when(day, w, 0)[0]).total_seconds() \
                            + (when(day, w, cfg["window_min"])[1] - t.iloc[-1]).total_seconds()
                        cov.append((site, ch, day, w, round(cfg["window_min"] * 60 - lost, 1)))
        pd.DataFrame(cov, columns=["site", "channel", "day", "window", "covered_s"]).to_csv(OUT / "coverage.csv", index=False)
        print(df.groupby(["line", "direction", "day", "window", "cls"]).size().unstack(fill_value=0))
        return

    if a.cmd == "targets":
        print(targets(cfg, hand).to_string())
        return

    df = pd.read_csv(OUT / "counts.csv")
    df = df[df.day == cfg["hand_day"]]
    hc = pd.read_csv(hand / "handcounts.csv").dropna(subset=["motorcycles", "other_vehicles"])
    lines = ["| line | window | direction | class | hand | counter | error % |", "|---" * 7 + "|"]
    for r in hc.itertuples():
        sub = df[(df.line == r.line) & (df.window == r.window) & (df.direction == r.direction) & (df.s < cfg["hand_min"] * 60)]
        for cls, h in (("motorcycle", r.motorcycles), ("other", r.other_vehicles)):
            c = int((sub.cls == cls).sum())
            err = f"{100 * (c - h) / h:+.0f}" if h else "-"
            lines.append(f"| {r.line} | {r.window} | {r.direction:+d} | {cls} | {h:.0f} | {c} | {err} |")
    (hand / "compare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
