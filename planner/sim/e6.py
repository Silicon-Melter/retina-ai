"""E6 scoring: one clearing variant against its baseline, paired run by run, on a trip file and on the E1 grid seeds.

    python -m sim.e6 --config config/huachiew_wide_calib.yaml --trips config/e6_trips.json --seeds 60-89
        [--pairs planner_c:planner,planner_fixed_c:planner_fixed,planner_c:naive,planner:naive]
        [--levels low,mid,high] [--incidents none,route1,corridor] [--sensing 0.5,1.2,0.3,5] [--out FILE]

Per pair (treatment:baseline), set (trips or grid), incident and level, and pooled over the levels: the ambulance's
saving (baseline trip - treatment trip, s) as a median and as a mean, each with a bootstrap 95 % CI; runs faster and
slower by more than 10 s; runs that never arrive (counted as CAP - departure); runs in which a held green reached the
90 s limit and was given back; and the extra delay of other traffic (treatment - baseline timeLoss per vehicle, paired
by vehicle id over the vehicles departing from 300 s before to 600 s after the ambulance; median and mean over the
runs). The
median saving is 0 whenever most trips never meet a failing hold, so the mean carries the benefit test (E6 in
docs/RESULTS.md at the repo root). Trips run without an incident; the grid runs every incident.
"""
import argparse
import json
import random
import statistics
from datetime import date
from pathlib import Path

from planner.netcfg import load
from sim.e3 import rid
from sim.paired import boot_ci, others_delay, time_loss
from sim.run import AMB_DEPART, CAP, ROOT, run_id

EXPIRED_S = 93.0  # a serve -> release this long is a hold that hit MAX_HOLD_S (90 s after the switch to green)
BY_S = 10.0


def boot_mean_ci(xs, n=10000, seed=0):
    """95% bootstrap CI of the mean."""
    rnd = random.Random(seed)
    ms = sorted(statistics.fmean(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def expired(log):
    """Holds in a control log [(t, cp, event, ...)] that ran to the limit and were given back."""
    since, n = {}, 0
    for t, cp, event, *_ in log:
        if event == "serve":
            since[cp] = t
        elif cp in since:
            n += event == "release" and t - since[cp] >= EXPIRED_S
            del since[cp]
    return n


def load_run(d, depart):
    """One run directory -> {trip s (censored at CAP), arrived, expired holds, other vehicles' timeLoss by id}."""
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    log = d / "control_log.json"
    return {"trip": CAP - depart if m["amb_trip_s"] is None else m["amb_trip_s"], "arrived": m["amb_trip_s"] is not None,
            "expired": expired(json.loads(log.read_text())) if log.exists() else 0,
            "loss": time_loss(d / "tripinfo.xml", (depart - 300, depart + 600))}


def row(base, treat):
    """Summary of paired runs (lists of load_run dicts, same order)."""
    d = [b["trip"] - t["trip"] for b, t in zip(base, treat)]
    return {"n": len(d), "base_median": statistics.median(b["trip"] for b in base),
            "treat_median": statistics.median(t["trip"] for t in treat),
            "median": statistics.median(d), "median_ci": boot_ci(d), "mean": statistics.fmean(d),
            "mean_ci": boot_mean_ci(d), "faster": sum(x > BY_S for x in d), "slower": sum(x < -BY_S for x in d),
            "wins": sum(x > 0 for x in d),
            "no_arrival": (sum(not b["arrived"] for b in base), sum(not t["arrived"] for t in treat)),
            "expired": (sum(b["expired"] > 0 for b in base), sum(t["expired"] > 0 for t in treat)),
            "others": [others_delay(b["loss"], t["loss"]) for b, t in zip(base, treat)]}


def fmt(r):
    return (f"{r['n']} | {r['base_median']:.0f} | {r['treat_median']:.0f} "
            f"| {r['median']:.0f} [{r['median_ci'][0]:.0f}, {r['median_ci'][1]:.0f}] "
            f"| {r['mean']:.1f} [{r['mean_ci'][0]:.1f}, {r['mean_ci'][1]:.1f}] | {r['faster']} / {r['slower']} "
            f"| {100 * r['wins'] / r['n']:.0f} % | {r['no_arrival'][0]} / {r['no_arrival'][1]} "
            f"| {r['expired'][0]} / {r['expired'][1]} | {statistics.median(r['others']):+.1f} / {statistics.fmean(r['others']):+.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew_wide_calib.yaml")
    ap.add_argument("--trips", type=Path, help="trip file (sim.e3 plan); its runs are read without an incident")
    ap.add_argument("--seeds", help="A-B: also the E1 grid runs of these seeds")
    ap.add_argument("--pairs", default="planner_c:planner,planner_fixed_c:planner_fixed,planner_c:naive,planner:naive")
    ap.add_argument("--grid-pairs", default="planner_c:planner", help="the pairs read on the grid seeds")
    ap.add_argument("--levels", default="low,mid,high")
    ap.add_argument("--incidents", default="none,route1,corridor", help="grid incidents")
    ap.add_argument("--sensing", help="COV,QSD,SSD,LAT: read the grid runs (both modes of a pair) with these sensing "
                                      "flags (E2)")
    ap.add_argument("--out", type=Path, help="default: <data>/reports/e6_<date>.md")
    a = ap.parse_args()
    data = load(a.config)[3]
    levels = a.levels.split(",")
    cache = {}

    def get(d, depart):
        if d not in cache:
            cache[d] = load_run(d, depart)
        return cache[d]

    sets = []  # (set name, incident, {level: [(run dir of mode m -> , depart)]})
    if a.trips:
        plan = json.loads(a.trips.read_text(encoding="utf-8"))["trips"]
        sets.append((f"trips ({a.trips.name})", "none",
                     lambda m, lv: [(data / "runs" / rid(m, lv, tr, "none"), tr["depart"]) for tr in plan]))
    if a.seeds:
        lo, hi = map(int, a.seeds.split("-"))
        sensing = tuple(map(float, a.sensing.split(","))) if a.sensing else None
        for inc in a.incidents.split(","):
            sets.append((f"grid (seeds {a.seeds}" + (f", sensing {a.sensing})" if a.sensing else ")"), inc, lambda m, lv, inc=inc: [
                (data / "runs" / run_id(m, lv, s, inc, fixed_end=True, sensing=sensing), AMB_DEPART)
                for s in range(lo, hi + 1)]))
    lines = [f"# E6 {date.today()}: paired clearing comparison, {a.config.name}", "",
             "Saving = baseline trip - treatment trip (s); a run that never arrives counts as CAP - departure. "
             f"Faster / slower: by more than {BY_S:.0f} s. Expired hold: a held green that reached the 90 s limit and "
             "was given back. Other traffic: treatment - baseline timeLoss per vehicle (median and mean over runs).", "",
             "| treatment vs baseline | set | incident | level | n | baseline median s | treatment median s "
             "| median saving s [95% CI] | mean saving s [95% CI] | faster / slower | treatment faster (any) "
             "| no arrival base / treat | runs with an expired hold base / treat | other traffic s/veh: median / mean |",
             "|---" * 14 + "|"]
    for name, inc, dirs in sets:
        for pair in (a.grid_pairs if name.startswith("grid") else a.pairs).split(","):
            treat, base = pair.split(":")
            pooled = ([], [])
            for lv in levels:
                b = [get(d, dep) for d, dep in dirs(base, lv)]
                t = [get(d, dep) for d, dep in dirs(treat, lv)]
                pooled[0].extend(b), pooled[1].extend(t)
                lines.append(f"| {treat} vs {base} | {name} | {inc} | {lv} | {fmt(row(b, t))} |")
            if len(levels) > 1:
                lines.append(f"| {treat} vs {base} | {name} | {inc} | **all** | {fmt(row(*pooled))} |")
    out = a.out or data / f"reports/e6_{date.today()}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
