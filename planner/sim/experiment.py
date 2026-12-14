"""Grid of runs (modes x levels x seeds, in parallel) -> markdown table of medians in data/reports/.

    python -m sim.experiment --modes none,naive --levels mid --seeds 0-4 [--jobs 4]
"""
import argparse
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from planner.netcfg import load
from sim.run import run_id

ROOT = Path(__file__).resolve().parents[1]
COLS = ["amb_trip_s", "amb_stops", "spillback_total_s", "junction_box_veh_s", "time_loss_s", "teleport_pct"]


def run(mode, level, seed, extra, config=ROOT / "config/huachiew.yaml", incident="none", reuse=False, fixed_end=False,
        sensing=None):
    """One sim.run; returns its metrics.json (read from the config's data dir). reuse: skip runs that have one.
    sensing: (coverage, queue_sd, speed_sd, latency) for sim.run's sensing flags, or None."""
    cmd = [sys.executable, "-W", "ignore", "-m", "sim.run", "--config", str(config), "--mode", mode, "--level", level,
           "--seed", str(seed), "--incident", incident] + (["--fixed-end"] if fixed_end else [])
    if sensing is not None:
        cmd += ["--coverage", str(sensing[0]), "--queue-sd", str(sensing[1]), "--speed-sd", str(sensing[2]),
                "--latency", str(sensing[3])]
    metrics = load(config)[3] / f"runs/{run_id(mode, level, seed, incident, fixed_end=fixed_end, sensing=sensing)}/metrics.json"
    if not (reuse and metrics.exists()):
        subprocess.run(cmd + extra, cwd=ROOT, check=True, capture_output=True)
    return json.loads(metrics.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="none,naive")
    ap.add_argument("--levels", default="mid")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--naive-x", default="150")
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew.yaml")
    args = ap.parse_args()

    lo, hi = map(int, args.seeds.split("-"))
    grid = [(m, lv, s) for lv in args.levels.split(",") for m in args.modes.split(",") for s in range(lo, hi + 1)]
    with ThreadPoolExecutor(args.jobs) as pool:
        res = list(pool.map(lambda g: run(*g, ["--naive-x", args.naive_x], args.config), grid))

    lines = [f"# Experiment {date.today()}: seeds {args.seeds}, naive x {args.naive_x} m (medians)", "",
             "| level | mode | runs | ambulance arrived | " + " | ".join(COLS) + " |",
             "|---" * (4 + len(COLS)) + "|"]
    for lv in args.levels.split(","):
        for m in args.modes.split(","):
            rs = [r for (gm, glv, _), r in zip(grid, res) if gm == m and glv == lv]
            arrived = [r for r in rs if r["amb_trip_s"] is not None]
            med = [statistics.median(r[c] for r in arrived) if arrived else "-" for c in COLS]
            lines.append(f"| {lv} | {m} | {len(rs)} | {len(arrived)} | " + " | ".join(f"{v:g}" if v != "-" else v
                                                                                       for v in med) + " |")
    lines += ["", "Per run:", ""] + [f"- {r['run']}: " + ", ".join(f"{c} {r[c]}" for c in COLS) for r in res]
    report = ROOT / f"data/reports/experiment_{date.today()}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 + len(args.modes.split(",")) * len(args.levels.split(","))]))
    print(report)


if __name__ == "__main__":
    main()
