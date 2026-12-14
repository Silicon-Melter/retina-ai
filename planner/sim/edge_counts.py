"""Vehicles entering given edges in 600-1500 s (the 15 min the runs score) per level and seed, without the ambulance:
the SUMO side of E4's GEH check against the archive counts (perception docs/e4/count_lines.yaml).

    python -m sim.edge_counts --config config/huachiew_wide_real.yaml --edges 25715078#0,198404624#22 \
        --levels low,mid,high --seeds 0-4 --out data/wide_real/reports/edge_counts.csv

GEH (hourly flows M model, C count): sqrt(2 (M - C)^2 / (M + C)); a 15-min count is x4 per hour.
"""
import argparse
import csv
import math
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree

import sumolib

from planner.netcfg import load
from sim import real_signals
from sim.run import ROOT

BEGIN, END = 600, 1500


def geh(m, c):
    """GEH of hourly flows m (model) and c (count)."""
    return math.sqrt(2 * (m - c) ** 2 / (m + c)) if m + c else 0.0


def entered(config, level, seed, edges):
    """{edge: vehicles entering it in [BEGIN, END)} of one run without the ambulance."""
    cfg, net_path, _, data = load(config)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "ed.add.xml").write_text(f'<additional><edgeData id="c" file="{tmp / "ed.xml"}" begin="{BEGIN}" '
                                        f'end="{END}" edges="{" ".join(edges)}"/></additional>\n')
        adds = [str(tmp / "ed.add.xml")]
        if cfg.get("signals"):
            real_signals.write(sumolib.net.readNet(str(net_path), withPrograms=True), cfg["signals"], seed,
                               tmp / "sig.add.xml", END)
            adds.append(str(tmp / "sig.add.xml"))
        subprocess.run([sumolib.checkBinary("sumo"), "-n", str(net_path), "-r", str(data / f"demand/{level}.rou.xml"),
                        "-a", ",".join(adds), "--seed", str(seed), "--time-to-teleport", "120", "--no-step-log", "true",
                        "--no-warnings", "true", "-e", str(END), *cfg.get("sumo_args", [])], check=True, capture_output=True)
        return {e.get("id"): int(e.get("entered", 0)) for e in ElementTree.parse(tmp / "ed.xml").getroot().iter("edge")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew_wide_real.yaml")
    ap.add_argument("--edges", required=True)
    ap.add_argument("--levels", default="low,mid,high")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    edges = a.edges.split(",")
    lo, hi = map(int, a.seeds.split("-"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "level", "seed", "edge", "entered_15min"])
        for lv in a.levels.split(","):
            for s in range(lo, hi + 1):
                got = entered(a.config, lv, s, edges)
                for e in edges:
                    w.writerow([a.config.name, lv, s, e, got.get(e, 0)])
    print(a.out)


if __name__ == "__main__":
    main()
