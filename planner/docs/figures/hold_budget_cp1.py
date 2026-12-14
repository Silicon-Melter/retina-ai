"""CP 1 green budget trade-off chart (route1-mid, held-out seeds 10-29). Run from the repo root:
    PYTHONPATH=. python docs/figures/hold_budget_cp1.py docs/figures/hold_budget_cp1
Needs the sim.run --max-hold 1:{30,45,60} and baseline runs in data/wide/runs."""
import json, statistics, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim.paired import time_loss, others_delay, boot_ci
from sim.run import run_id, CAP, AMB_DEPART
R = Path("data/wide/runs"); seeds = range(10, 30)
def d(m, s, kw): return R / run_id(m, "mid", s, "route1", fixed_end=True, **kw)
def tr(p):
    t = json.loads((p / "metrics.json").read_text())["amb_trip_s"]; return t if t is not None else CAP - AMB_DEPART
tn = [time_loss(d("none", s, {}) / "tripinfo.xml") for s in seeds]
def point(m, kw):
    t = statistics.median(tr(d(m, s, kw)) for s in seeds)
    od = [others_delay(a, time_loss(d(m, s, kw) / "tripinfo.xml")) for a, s in zip(tn, seeds)]
    return t, statistics.median(od), boot_ci(od)
ret = [("30 s", {"max_hold": {1: 30.0}}), ("45 s", {"max_hold": {1: 45.0}}), ("60 s", {"max_hold": {1: 60.0}}), ("no limit", {})]
base = [("No help", "none"), ("Green at every light", "naive"), ("Shortest route", "shortest"),
        ("Route choice only", "planner_noclear"), ("Early greens, usual route", "planner_fixed")]
rp = [(n, *point("planner", kw)) for n, kw in ret]
bp = [(n, *point(m, {})) for n, m in base]
json.dump({"retina": rp, "baselines": bp}, open(sys.argv[1] + ".json", "w"), indent=1)
SURF, INK, INK2, MUTED, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(9, 5.6), dpi=200, facecolor=SURF); ax.set_facecolor(SURF)
ax.axvspan(-5, 5, color="#e8f1fb", zorder=0, lw=0)
ax.text(-4.6, 338, "pass bar for other traffic:\n≤ +5 s per vehicle", ha="left", va="bottom", fontsize=9, color=INK2)
for n, t, o, (lo, hi) in bp:
    ax.plot([lo, hi], [t, t], color=ORANGE, lw=2, alpha=.35, solid_capstyle="round", zorder=2)
    ax.plot(o, t, "o", ms=9, color=ORANGE, mec=SURF, mew=2, zorder=4)
xs, ys = [p[2] for p in rp], [p[1] for p in rp]
ax.plot(xs, ys, color=BLUE, lw=2, zorder=3)
for n, t, o, (lo, hi) in rp:
    ax.plot([lo, hi], [t, t], color=BLUE, lw=2, alpha=.35, solid_capstyle="round", zorder=2)
    ax.plot(o, t, "o", ms=10, color=BLUE, mec=SURF, mew=2, zorder=5)
off = {"No help": (8, 4), "Green at every light": (8, 6), "Shortest route": (10, 4), "Route choice only": (10, -14),
       "Early greens, usual route": (8, -14)}
for n, t, o, _ in bp:
    if n == "Route choice only": continue
    label = f"{n}  {t:.0f} s"
    if n == "Shortest route":
        label = f"Shortest route {t:.0f} s  ·  Route choice only {[x for x in bp if x[0] == 'Route choice only'][0][1]:.0f} s"
    ax.annotate(label, (o, t), xytext=off[n], textcoords="offset points", fontsize=9.5, color=INK2)
roff = {"30 s": (-10, 8), "45 s": (-10, -16), "60 s": (8, 4), "no limit": (8, 6)}
for n, t, o, _ in rp:
    ax.annotate(f"RETINA, {n}  {t:.0f} s", (o, t), xytext=roff[n], textcoords="offset points", fontsize=10,
                color=INK, fontweight="bold", ha="right" if roff[n][0] < 0 else "left")
ax.set_xlim(-5, 34); ax.set_ylim(330, 760)
ax.set_xlabel("Extra delay for other drivers vs no help (s per vehicle, median; bar = 95% CI)", color=INK2)
ax.set_ylabel("Ambulance trip (s, median)", color=INK2)
ax.set_title("Limiting the hold at one junction trades ambulance time against other drivers' delay",
             loc="left", fontsize=12.5, color=INK, pad=22)
ax.text(0, 1.015, "SUMO, Hua Chiew net, mid demand, usual route blocked; 20 held-out seeds. Lower and further left is better.",
        transform=ax.transAxes, fontsize=9, color=INK2)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#d6d5d0")
ax.tick_params(colors=INK2); ax.grid(color="#ecebe7", lw=.8, zorder=0); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=2, ms=8, label="RETINA, green budget at the detour junction"),
                   Line2D([], [], color=ORANGE, marker="o", lw=0, ms=8, label="Baselines")],
          loc="upper right", frameon=False, fontsize=9.5, labelcolor=INK2)
fig.tight_layout(); fig.savefig(sys.argv[1] + ".png", facecolor=SURF)
print(sys.argv[1] + ".png")
