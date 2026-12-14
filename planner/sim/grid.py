"""Grid of runs (modes x levels x incidents x seeds, in parallel) -> markdown table of the ambulance's trip.

    python -m sim.grid --config config/huachiew_wide.yaml --modes none,planner_fixed,shortest,planner_noclear,planner \
        --levels mid --incidents none,route1 --seeds 0-4 [--jobs 4]

Per (mode, level, incident): realized trip (median, min-max over seeds), the route chosen (corridor for the modes that
don't choose), |predicted - realized| / realized for the modes that predict, spillback-seconds, teleports and the
vehicles still running when the run ends (from tripinfo; and those among them in the net for 900 s or more) as %
of those inserted, and the mean halting cars on the
5 links before the CPs between 600 s and departure (queues.json; '-' unless every run's route has 5 CPs).
"""
import argparse
import json
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

from planner.netcfg import load
from sim.experiment import run
from sim.run import ROOT, run_id


def running_pct(data, rid):
    """(% of inserted vehicles still running at the end of the run, % running and in the net for 900 s or more)."""
    trips = ElementTree.parse(data / "runs" / rid / "tripinfo.xml").getroot().findall("tripinfo")
    run = [t for t in trips if float(t.get("arrival")) < 0]
    return (100 * len(run) / max(len(trips), 1),
            100 * sum(float(t.get("duration")) >= 900 for t in run) / max(len(trips), 1))


def med(xs):
    return f"{statistics.median(xs):g}" if xs else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew_wide.yaml")
    ap.add_argument("--modes", default="none,planner_fixed,shortest,planner_noclear,planner")
    ap.add_argument("--levels", default="mid")
    ap.add_argument("--incidents", default="none")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--reuse", action="store_true", help="read the metrics of runs already done instead of rerunning")
    ap.add_argument("--fixed-end", action="store_true", help="every run lasts to 2400 s (sim.run --fixed-end)")
    ap.add_argument("--sensing", help="COV,QSD,SSD,LAT: coverage, queue sd, speed sd, latency s (sim.run flags)")
    ap.add_argument("--out", type=Path, help="default: <data>/reports/grid_<date>.md")
    args = ap.parse_args()

    data = load(args.config)[3]
    sensing = tuple(map(float, args.sensing.split(","))) if args.sensing else None
    lo, hi = map(int, args.seeds.split("-"))
    grid = [(inc, lv, m, s) for inc in args.incidents.split(",") for lv in args.levels.split(",")
            for m in args.modes.split(",") for s in range(lo, hi + 1)]
    with ThreadPoolExecutor(args.jobs) as pool:
        res = list(pool.map(lambda g: run(g[2], g[1], g[3], [], args.config, g[0], args.reuse, args.fixed_end, sensing), grid))

    lines = [f"# Grid {date.today()}: {args.config.name}, seeds {args.seeds}", "",
             "| incident | level | mode | arrived | trip median (min-max) s | route via | ETA error % | spillback s | "
             "teleport % | running at end % / of which 900 s+ | CP queues |", "|---" * 11 + "|"]
    for inc in args.incidents.split(","):
        for lv in args.levels.split(","):
            for m in args.modes.split(","):
                rs = [(g, r) for g, r in zip(grid, res) if g[:3] == (inc, lv, m)]
                ok = [r for _, r in rs if r["amb_trip_s"] is not None]
                trips = [r["amb_trip_s"] for r in ok]
                via = Counter(" > ".join(r["route"]["via"]) if "route" in r else "corridor" for r in ok)
                err = [100 * abs(r["route"]["predicted_eta_s"] - r["amb_trip_s"]) / r["amb_trip_s"] for r in ok
                       if "predicted_eta_s" in r.get("route", {})]
                qs = [json.loads((data / "runs" / run_id(m, lv, g[3], inc, fixed_end=args.fixed_end, sensing=sensing) / "queues.json").read_text())
                      for g, _ in rs]
                lines.append(
                    f"| {inc} | {lv} | {m} | {len(ok)}/{len(rs)} | {med(trips)} ({min(trips, default='-')}-"
                    f"{max(trips, default='-')}) | {'; '.join(f'{v}x {k}' for k, v in via.most_common())} | "
                    f"{med([round(e) for e in err])} | {med([r['spillback_total_s'] for r in ok])} | "
                    f"{med([r['teleport_pct'] for _, r in rs])} | "
                    f"{' / '.join(med([round(running_pct(data, run_id(m, lv, g[3], inc, fixed_end=args.fixed_end, sensing=sensing))[i], 1) for g, _ in rs]) for i in (0, 1))} | "
                    f"{' / '.join(f'{statistics.mean(q[i] for q in qs):.1f}' for i in range(5)) if all(len(q) == 6 for q in qs) else '-'} |")
    lines += ["", "Per run: run, trip s, route via, predicted s", ""]
    for r in res:
        route = r.get("route", {})
        lines.append(f"- {r['run']}: {r['amb_trip_s']} s, {' > '.join(route.get('via', ['corridor']))}, "
                     f"{route.get('predicted_eta_s', '-')}")
    out = args.out or data / f"reports/grid_{date.today()}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
