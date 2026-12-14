"""E4 supply: what each counted approach can discharge, from the counter's crossings (data/e4/counts.csv), for
calibrating the SUMO network before its demand (experiment E4; results in docs/RESULTS.md at the repo root).

    python scripts/e4_supply.py     # -> data/e4/supply.csv, one row per line, direction, day and window

Per line direction and window:
- green intervals: runs of crossings no more than MERGE_S apart, at least MIN_GREEN_S long, each extended by
  HEADWAY_S after its last crossing (the green goes on while the last vehicle clears). Under light flow a green ends
  early in the data, so the share is a lower bound;
- green_share: their total over the covered seconds; cycle_s: median gap between the starts of consecutive greens
  (compare the lamp cycles in docs/figures/e4_cycles.json);
- sat_moto_per_s, sat_other_per_s: the 90th percentile over every green interval's 10-s slices of crossings per
  second, by class; continuous: the approach was never empty for 60 s (not signal-limited at the line).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/e4"
MERGE_S, MIN_GREEN_S, HEADWAY_S, SLICE_S = 6.0, 5.0, 2.0, 10.0


def greens(s, merge_s=MERGE_S, min_s=MIN_GREEN_S):
    """[(start, end)] of runs of the sorted crossing times s with gaps <= merge_s, at least min_s long."""
    if len(s) == 0:
        return []
    out, a, b = [], s[0], s[0]
    for x in s[1:]:
        if x - b > merge_s:
            if b - a >= min_s:
                out.append((a, b + HEADWAY_S))
            a = x
        b = x
    if b - a >= min_s:
        out.append((a, b + HEADWAY_S))
    return out


def sat_rate(s, ivs, q=90):
    """The q-th percentile of crossings per second over every full SLICE_S slice inside the green intervals."""
    rates = []
    for a, b in ivs:
        for t in np.arange(a, b - SLICE_S + 1e-9, SLICE_S):
            rates.append(((s >= t) & (s < t + SLICE_S)).sum() / SLICE_S)
    return float(np.percentile(rates, q)) if rates else np.nan


def main():
    cfg = yaml.safe_load((ROOT / "docs/e4/count_lines.yaml").read_text())
    df = pd.read_csv(OUT / "counts.csv")
    cov = pd.read_csv(OUT / "coverage.csv")
    rows = []
    for k, ln in cfg["lines"].items():
        for d, m in ln["directions"].items():
            for day in cfg["days"]:
                for w in cfg["windows"]:
                    c = cov[(cov.site == ln["site"]) & (cov.channel == ln["channel"]) & (cov.day == day) & (cov.window == w)]
                    if c.empty or c.covered_s.iloc[0] < 720:
                        continue
                    sub = df[(df.line == k) & (df.direction == int(d)) & (df.day == day) & (df.window == w)]
                    s = np.sort(sub.s.to_numpy())
                    ivs = greens(s)
                    starts = np.array([a for a, _ in ivs])
                    gaps = np.diff(s) if len(s) > 1 else np.array([900.0])
                    rows.append({"line": k, "direction": int(d), "edge": m.get("sumo_edge"),
                                 "confidence": m.get("auto", {}).get("confidence"), "day": day, "window": w,
                                 "n": len(s), "greens": len(ivs),
                                 "green_share": round(sum(b - a for a, b in ivs) / c.covered_s.iloc[0], 3),
                                 "cycle_s": round(float(np.median(np.diff(starts))), 1) if len(starts) > 2 else np.nan,
                                 "continuous": bool(gaps.max() < 60),
                                 "sat_moto_per_s": round(sat_rate(np.sort(sub[sub.cls == "motorcycle"].s.to_numpy()), ivs), 3),
                                 "sat_other_per_s": round(sat_rate(np.sort(sub[sub.cls == "other"].s.to_numpy()), ivs), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "supply.csv", index=False)
    print(out.groupby(["line", "direction", "edge", "confidence"])[
        ["green_share", "cycle_s", "sat_moto_per_s", "sat_other_per_s", "n"]].median().round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
