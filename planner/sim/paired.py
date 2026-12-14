"""Paired comparison of the planner against each baseline mode over a grid of runs (same seed = same traffic).

    python -m sim.paired --config config/huachiew_wide.yaml --levels low,mid,high --incidents none,route1,corridor \
        --seeds 0-29 --fixed-end

Per (incident, level, baseline): the ambulance's saving (baseline trip - planner trip, s) as a median with a bootstrap
95% CI, the median saving in %, seeds where the planner is faster, the Wilcoxon signed-rank p, and the extra delay of
other traffic (planner - baseline timeLoss per vehicle, paired by vehicle id over the vehicles that depart 600-1500 s).
A trip that never arrives counts as CAP - AMB_DEPART s (censored; this favours the baseline). Other traffic's delay is
only fair with --fixed-end: otherwise a run ends 300 s after its ambulance arrives, so faster runs count less delay.
"""
import argparse
import json
import random
import statistics
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

from scipy.stats import wilcoxon

from planner.netcfg import load
from sim.run import AMB_DEPART, CAP, ROOT, run_id

WINDOW = (AMB_DEPART - 300, AMB_DEPART + 600)


def trip(metrics):
    """(trip s, censored): a run whose ambulance never arrived counts as the longest possible trip."""
    t = metrics["amb_trip_s"]
    return (CAP - AMB_DEPART, True) if t is None else (t, False)


def boot_ci(xs, n=10000, seed=0):
    """95% bootstrap CI of the median."""
    rnd = random.Random(seed)
    ms = sorted(statistics.median(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def compare(base, treat):
    """Paired savings base - treat (lists of trip s, same seeds in the same order) -> summary dict."""
    d = [b - t for b, t in zip(base, treat)]
    lo, hi = boot_ci(d)
    return {"n": len(d), "median_s": statistics.median(d), "ci": (lo, hi),
            "median_pct": statistics.median(100 * x / b for x, b in zip(d, base)),
            "wins": sum(x > 0 for x in d), "p": wilcoxon(d).pvalue if any(d) else 1.0}


def time_loss(tripinfo, window=WINDOW):
    """{vehicle id: timeLoss s} for the non-ambulance vehicles departing inside window, finished or not."""
    return {t.get("id"): float(t.get("timeLoss")) for t in ElementTree.parse(tripinfo).getroot().iter("tripinfo")
            if t.get("id") != "amb" and window[0] <= float(t.get("depart")) <= window[1]}


def others_delay(base, treat):
    """Mean extra timeLoss per vehicle (treat - base) over the vehicle ids in both dicts."""
    ids = base.keys() & treat.keys()
    return statistics.mean(treat[i] - base[i] for i in ids) if ids else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew_wide.yaml")
    ap.add_argument("--treatment", default="planner")
    ap.add_argument("--baselines", default="none,naive,shortest,planner_noclear,planner_fixed")
    ap.add_argument("--levels", default="low,mid,high")
    ap.add_argument("--incidents", default="none,route1,corridor")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--fixed-end", action="store_true", help="read the --fixed-end runs")
    ap.add_argument("--sensing", help="COV,QSD,SSD,LAT: read the treatment's runs with these sensing flags "
                                      "(baselines stay on SUMO's truth)")
    ap.add_argument("--out", type=Path, help="default: <data>/reports/paired_<date>.md")
    args = ap.parse_args()

    data = load(args.config)[3]
    sensing = tuple(map(float, args.sensing.split(","))) if args.sensing else None
    lo, hi = map(int, args.seeds.split("-"))
    seeds = range(lo, hi + 1)

    def runs(mode, lv, inc):
        sens = sensing if mode == args.treatment else None
        dirs = [data / "runs" / run_id(mode, lv, s, inc, fixed_end=args.fixed_end, sensing=sens) for s in seeds]
        return [json.loads((d / "metrics.json").read_text(encoding="utf-8")) for d in dirs], dirs

    lines = [f"# Paired comparison {date.today()}: {args.treatment} vs baselines, {args.config.name}, seeds {args.seeds}"
             + (", fixed end" if args.fixed_end else "") + (f", {args.treatment} sensing {args.sensing}" if sensing else ""),
             "",
             f"Saving = baseline trip - {args.treatment} trip (s). Other traffic = extra timeLoss per vehicle departing "
             f"{WINDOW[0]}-{WINDOW[1]} s" + ("." if args.fixed_end else
                                             " (NOT comparable: runs end 300 s after arrival; use --fixed-end)."), "",
             "| incident | level | baseline | n | median saving s [95% CI] | median saving % | faster | Wilcoxon p "
             "| censored base / treat | other traffic s/veh |", "|---" * 10 + "|"]
    for inc in args.incidents.split(","):
        for lv in args.levels.split(","):
            tm, tdirs = runs(args.treatment, lv, inc)
            tt = [trip(m) for m in tm]
            tl = [time_loss(d / "tripinfo.xml") for d in tdirs]
            for b in args.baselines.split(","):
                bm, bdirs = runs(b, lv, inc)
                bt = [trip(m) for m in bm]
                c = compare([x for x, _ in bt], [x for x, _ in tt])
                od = statistics.median(others_delay(time_loss(d / "tripinfo.xml"), t) for d, t in zip(bdirs, tl))
                lines.append(f"| {inc} | {lv} | {b} | {c['n']} | {c['median_s']:.0f} [{c['ci'][0]:.0f}, {c['ci'][1]:.0f}] "
                             f"| {c['median_pct']:.0f} | {c['wins']}/{c['n']} | {c['p']:.3g} "
                             f"| {sum(x for _, x in bt)} / {sum(x for _, x in tt)} | {od:+.1f} |")
    out = args.out or data / f"reports/paired_{date.today()}{'_fixed' if args.fixed_end else ''}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
