"""E4 signal cycles on 11 Nov 2026 (pedestrian green at DS-33 ch 59 and PP-03 ch 17, vehicle green at PN-10 ch 30) vs
SUMO's 90 s plans. Run from the repo root after the lamp_series.py hours are in data/e4/lamps (only derived numbers
go in the .json / .png):
    python docs/figures/e4_cycles.py docs/figures/e4_cycles"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from lamp_series import cycles, on_intervals, otsu  # noqa: E402

# (file key, label, merge_s, min_on_s): PN-10's LED vehicle head flickers on camera and its green is seen from the
# side, so short dropouts are bridged up to 15 s (its reds last minutes) and a green counts from 8 s
SITES = [("DS-33_59", "DS-33 (Yommarat)", 3.0, 4.0), ("PP-03_17", "PP-03 (Lan Luang)", 3.0, 4.0),
         ("PN-10_30", "PN-10 (Phan Phiphop)", 15.0, 8.0)]
MIN_D = 5.0  # hours whose on / off levels don't separate (glare) are left out
SUMO_S = 90  # all 38 lights in the Hua Chiew net: netconvert's default two-phase plan

out = {}
for key, _, merge_s, min_on_s in SITES:
    for f in sorted(Path("data/e4/lamps").glob(f"{key}_*.csv")):
        rows = list(csv.DictReader(f.open()))
        ts = [dt.datetime.fromisoformat(r["t"]).timestamp() for r in rows]
        g = [float(r["green_green"]) for r in rows]
        th, d = otsu(g)
        runs = on_intervals(ts, [x > th for x in g], merge_s)
        out[f"{key} {f.stem[-2:]}"] = {"hour": int(f.stem[-2:]), "th": round(th, 1), "d": round(d, 2),
                                       "walks_s": [round(b - a, 1) for a, b in runs if b - a >= min_on_s],
                                       "cycles_s": [round(c, 1) for c in cycles(runs, min_on_s)]}
json.dump(out, open(sys.argv[1] + ".json", "w"), indent=1)

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#ecebe7"
COL = {"DS-33_59": "#2a78d6", "PP-03_17": "#eb6834", "PN-10_30": "#1baf7a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(9, 5.4), dpi=200, facecolor=SURF)
ax.set_facecolor(SURF)
for k, (key, name, _, _) in enumerate(SITES):
    pts = sorted((v["hour"], v) for kk, v in out.items() if kk.startswith(key))
    x = np.array([h + 0.5 + (k - 1) * 0.2 for h, _ in pts])
    ok = np.array([v["d"] >= MIN_D and len(v["cycles_s"]) >= 3 for _, v in pts])
    med = np.array([np.median(v["cycles_s"]) if v["cycles_s"] else np.nan for _, v in pts])
    lo = np.array([np.quantile(v["cycles_s"], .1) if v["cycles_s"] else np.nan for _, v in pts])
    hi = np.array([np.quantile(v["cycles_s"], .9) if v["cycles_s"] else np.nan for _, v in pts])
    for xi, l, h, o in zip(x, lo, hi, ok):
        if o:
            ax.plot([xi, xi], [l, h], color=COL[key], lw=2, alpha=.35, solid_capstyle="round", zorder=2)
    ax.plot(x, np.where(ok, med, np.nan), "o-", color=COL[key], ms=8, lw=2, mec=SURF, mew=2, zorder=4, label=name)
    ax.plot(x[~ok], [25] * int((~ok).sum()), "x", color=COL[key], ms=7, mew=2, zorder=4)
ax.axhline(SUMO_S, color=INK2, lw=1.5, ls="--", zorder=3)
ax.text(6.1, SUMO_S + 8, "SUMO: every light, 90 s", ha="left", fontsize=9.5, color=INK2)
ax.text(21.95, 40, "× = hour not readable: lamp on / off levels\ndon't separate (d' < 5; glare at dawn and dusk)",
        ha="right", fontsize=9, color=INK2)
ax.set_xlim(6, 22)
ax.set_ylim(0, 720)
ax.set_xticks(range(6, 23, 2))
ax.set_xticklabels([f"{h:02d}:00" for h in range(6, 23, 2)])
ax.set_ylabel("Cycle length (s): median, bar = 10th-90th percentile", color=INK2)
ax.set_title("Real signal cycles are 1-5x SUMO's; DS-33 and PN-10 have no fixed daytime length", loc="left",
             fontsize=12.5, color=INK, pad=22)
ax.text(0, 1.015, "BMA archive, Wed 11 Nov 2026: time between greens, per hour (pedestrian lamp; vehicle lamp at "
        "PN-10).", transform=ax.transAxes, fontsize=9, color=INK2)
ax.legend(frameon=False, loc="upper right", labelcolor=INK)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#d6d5d0")
ax.tick_params(colors=INK2)
ax.grid(color=GRID, lw=.8, zorder=0)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(sys.argv[1] + ".png", facecolor=SURF)
