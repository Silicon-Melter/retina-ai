"""E4b: demand calibrated to the BMA archive counts (perception `scripts/e4_counts.py targets` -> targets.csv:
per counted SUMO edge, day and 15-min window, motorcycles and other vehicles). Results: docs/RESULTS.md
(repo root), E4b demand calibration.

    python -m sim.calibrate build --config config/huachiew_wide_calib.yaml --targets ../perception/data/e4/targets.csv
    python -m sim.calibrate check --config config/huachiew_wide_calib.yaml --targets ... --seeds 0-4 --out <report.md>

build, per window; levels low / mid / high are the windows ranked by their total count on the calibration days
(every day but the held-out one, averaged):
1. the base demand (config `calib.base`, the uncalibrated level files: background trips and corridor flows), with the
   motorcycle type made to filter between cars (sublanes, config `sumo_args`);
2. the base's flow on each counted edge over the scored 15 min (one run, seed 0);
3. the residual per class: count minus the base's share (base vehicles are MIX motorcycles), floored at 0, as a rate
   over the whole run;
4. SUMO's routeSampler, once for motorcycles and once for other vehicles, draws candidate routes (local ones: from
   200-600 m before a counted edge to 200-600 m after it; `--candidates fringe` for random trips across the net)
   until each counted edge meets its residual;
5. base + drawn vehicles, sorted by departure -> <data>/demand/<level>.rou.xml, and the level -> window map in
   <data>/demand/levels.json.
Steps 2-4 repeat (`--iterations`): each pass adds the shortfall or removes the excess per edge, but adds nothing on
an edge that is jammed (mean speed < JAM_MS): more demand can't pass a jam, so it is reported as a capacity limit.
check: GEH of the simulated flow on each counted edge against the held-out day's count, and teleports and vehicles not
inserted, per level over the seeds.
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import sumolib

from planner.netcfg import load
from sim import real_signals
from sim.demand import MIX
from sim.edge_counts import BEGIN, END as SCORE_END, geh
from sim.run import CAP, ROOT

HELD_OUT = "2026-11-11"
LEVEL_WINDOWS = ("08:00", "13:00", "17:30")   # the windows ranked into low / mid / high
LEVELS = ("low", "mid", "high")
CANDIDATE_PERIOD = 0.1   # s between candidate trips over CAP: 24,000 candidates
FRINGE = 5               # randomTrips --fringe-factor: most traffic here passes through the net
JAM_MS = 2.0             # an edge whose mean speed over the scored 15 min is below this is jammed
# Motorcycles filter between cars: free lateral position, a small lateral gap (sublane model, config sumo_args)
MOTORCYCLE = '  <vType id="motorcycle" vClass="motorcycle" latAlignment="arbitrary" minGapLat="0.25" minGap="1.0"/>\n'
OTHER = {t: p / (1 - MIX["motorcycle"]) for t, p in MIX.items() if t != "motorcycle"}


def tools():
    return Path(os.environ.get("SUMO_HOME") or __import__("sumo").SUMO_HOME) / "tools"


def target_table(path, held_out=HELD_OUT):
    """(calibration targets, held-out targets): DataFrames edge, window, motorcycles, others per 15 min; the
    calibration side averages the other days."""
    t = pd.read_csv(path)
    cal = t[t.day != held_out].groupby(["edge", "window"], as_index=False)[["motorcycles", "others"]].mean()
    return cal, t[t.day == held_out][["edge", "window", "motorcycles", "others"]]


def level_windows(cal):
    """{level: window}, windows ranked by total count over the edges counted in every window."""
    full = cal.groupby("edge").window.nunique()
    common = cal[cal.edge.isin(full[full == cal.window.nunique()].index)]
    ranked = (common.assign(n=common.motorcycles + common.others).groupby("window").n.sum().sort_values().index)
    assert len(ranked) == len(LEVELS), f"need {len(LEVELS)} windows, got {list(ranked)}"
    return dict(zip(LEVELS, ranked))


def simulate(net_path, cfg, demand, seed, edges, work):
    """One run without the ambulance: ({edge: vehicles entering it in the scored 15 min}, {edge: mean speed m/s},
    statistics dict)."""
    work = Path(work)
    (work / "ed.add.xml").write_text(f'<additional><edgeData id="c" file="{work / "ed.xml"}" begin="{BEGIN}" '
                                     f'end="{SCORE_END}" edges="{" ".join(edges)}"/></additional>\n')
    adds = [str(work / "ed.add.xml")]
    if cfg.get("signals"):
        real_signals.write(sumolib.net.readNet(str(net_path), withPrograms=True), cfg["signals"], seed,
                           work / "sig.add.xml", CAP)
        adds.append(str(work / "sig.add.xml"))
    subprocess.run([sumolib.checkBinary("sumo"), "-n", str(net_path), "-r", str(demand), "-a", ",".join(adds),
                    "--seed", str(seed), "--time-to-teleport", "120", "--no-step-log", "true", "--no-warnings", "true",
                    "-e", str(CAP), "--statistic-output", str(work / "stats.xml"), *cfg.get("sumo_args", [])],
                   check=True, capture_output=True)
    ed = list(ElementTree.parse(work / "ed.xml").getroot().iter("edge"))
    flow = {e.get("id"): int(e.get("entered", 0)) for e in ed}
    speed = {e.get("id"): float(e.get("speed", 0)) for e in ed}
    root = ElementTree.parse(work / "stats.xml").getroot()
    v, t = root.find("vehicles"), root.find("teleports")
    stats = {"loaded": int(v.get("loaded")), "inserted": int(v.get("inserted")), "waiting": int(v.get("waiting")),
             "teleports": int(t.get("total"))}
    return {e: flow.get(e, 0) for e in edges}, {e: speed.get(e, 0.0) for e in edges}, stats


def candidates(net_path, out, seed=1):
    """Routed random trips over all passenger edges (fringe-weighted), as a route file for routeSampler."""
    subprocess.run([sys.executable, str(tools() / "randomTrips.py"), "-n", str(net_path), "-b", "0", "-e", str(CAP),
                    "-p", str(CANDIDATE_PERIOD), "--seed", str(seed), "--fringe-factor", str(FRINGE),
                    "--edge-permission", "passenger", "--min-distance", "300", "--validate",
                    "-o", str(out.with_suffix(".trips.xml")), "-r", str(out)],
                   check=True, capture_output=True, env={**os.environ, "SUMO_HOME": str(tools().parent)})


LOCAL_M = (200.0, 600.0)  # local candidates start and end this far (along the roads) before and after a counted edge
LOCAL_PER_EDGE = 300


def reach(edge, forward, lo, hi):
    """{edge: metres} of the edges lo..hi metres along the roads after (forward) or before edge (Dijkstra on lengths)."""
    import heapq
    best, heap, out = {edge: 0.0}, [(0.0, edge.getID(), edge)], {}
    while heap:
        d, _, e = heapq.heappop(heap)
        if d > best.get(e, math.inf) or d > hi:
            continue
        if d >= lo and e is not edge:
            out[e] = d
        nxt = e.getOutgoing() if forward else e.getIncoming()
        for x in nxt:
            nd = d + (x.getLength() if forward else e.getLength())
            if x.allows("passenger") and nd < best.get(x, math.inf):
                best[x] = nd
                heapq.heappush(heap, (nd, x.getID(), x))
    return out


def local_candidates(net, edges, out, seed=1):
    """Routes of LOCAL_PER_EDGE random (origin, destination) pairs per counted edge: origin LOCAL_M before it,
    destination LOCAL_M after it, shortest paths through it. Trips that cross the whole net load streets no camera
    sees, and SUMO's old town gridlocks before the counted edges get their flow (2026-11-27)."""
    import random
    rng = random.Random(seed)
    lines = ["<routes>"]
    n = 0
    for eid in edges:
        e = net.getEdge(eid)
        ups, downs = list(reach(e, False, *LOCAL_M)), list(reach(e, True, *LOCAL_M))
        for _ in range(LOCAL_PER_EDGE if ups and downs else 0):
            a, b = rng.choice(ups), rng.choice(downs)
            p1, _ = net.getShortestPath(a, e, vClass="passenger")
            p2, _ = net.getShortestPath(e, b, vClass="passenger")
            ids = [x.getID() for x in (p1 or []) + (p2 or [])[1:]]
            if p1 and p2 and not any(a != b and a.lstrip("-") == b.lstrip("-") for a, b in zip(ids, ids[1:])):  # no U-turn
                lines.append(f'  <route id="c{n}" edges="{" ".join(ids)}"/>')
                n += 1
    out.write_text("\n".join(lines + ["</routes>"]) + "\n")
    return n


def sample(routes, counts, vtype, prefix, out, seed):
    """routeSampler: vehicles of type vtype on candidate routes so each edge of counts {edge: vehicles over CAP} is
    met; writes out (vehicles sorted by departure)."""
    data = out.with_suffix(".counts.xml")
    data.write_text(f'<data>\n  <interval id="c" begin="0" end="{CAP}">\n'
                    + "".join(f'    <edge id="{e}" entered="{n:.0f}"/>\n' for e, n in counts.items() if n >= 0.5)
                    + "  </interval>\n</data>\n")
    subprocess.run([sys.executable, str(tools() / "routeSampler.py"), "-r", str(routes), "-d", str(data),
                    "--edgedata-attribute", "entered", "-o", str(out), "--prefix", prefix, "-b", "0", "-e", str(CAP),
                    "--seed", str(seed), "--optimize", "full",
                    "-a", f'type="{vtype}" departLane="best" departSpeed="avg"'],
                   check=True, capture_output=True, env={**os.environ, "SUMO_HOME": str(tools().parent)})


def merge(base, extra, out):
    """base's types, routes and flows (motorcycle filtering, `other` type distribution added) and every vehicle of base
    and the extra files, sorted by departure."""
    root = ElementTree.parse(base).getroot()
    head, vehicles = [], []
    for el in root:
        if el.tag == "vehicle":
            vehicles.append(el)
        elif not (el.tag == "vType" and el.get("id") == "motorcycle"):
            head.append(el)
    for f in extra:
        vehicles += list(ElementTree.parse(f).getroot().iter("vehicle"))
    vehicles.sort(key=lambda v: float(v.get("depart")))
    other = ElementTree.Element("vTypeDistribution", id="other", vTypes=" ".join(OTHER),
                                probabilities=" ".join(f"{p:.4f}" for p in OTHER.values()))
    n_types = sum(el.tag == "vType" for el in head)  # after the types it draws from
    with open(out, "w") as f:
        f.write("<routes>\n" + MOTORCYCLE)
        for el in head[:n_types] + [other] + head[n_types:] + vehicles:
            el.tail = None
            f.write("  " + ElementTree.tostring(el, encoding="unicode").strip() + "\n")
        f.write("</routes>\n")


def build(args):
    cfg, net_path, _, data = load(args.config)
    cal, _ = target_table(args.targets)
    if args.windows:  # one level per given window, named w<HHMM> (the fresh test windows)
        levels = {f"w{w.replace(':', '')}": w for w in args.windows.split(",")}
    else:
        levels = level_windows(cal[cal.window.isin(LEVEL_WINDOWS)])
    out = data / args.demand_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "levels.json").write_text(json.dumps(levels, indent=1) + "\n")
    base_dir = ROOT / cfg["calib"]["base"]
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        cand = work / "cand.rou.xml"
        if args.candidates == "local":
            net = sumolib.net.readNet(str(net_path))
            print(f"{local_candidates(net, sorted(cal.edge.unique()), cand)} local candidate routes", flush=True)
        else:
            candidates(net_path, cand)
        for level, w in levels.items():
            t = cal[cal.window == w].set_index("edge")
            edges = list(t.index)
            base_file = base_dir / f"{level if level in LEVELS else 'mid'}.rou.xml"  # fresh windows start from mid
            merge(base_file, [], work / "base.rou.xml")
            base, _, _ = simulate(net_path, cfg, work / "base.rou.xml", 0, edges, work)
            scale = CAP / (SCORE_END - BEGIN)  # a 15-min count as vehicles over the whole run
            res = {c: {e: max(0.0, t.loc[e, c] - base[e] * share) * scale for e in edges}
                   for c, share in (("motorcycles", MIX["motorcycle"]), ("others", 1 - MIX["motorcycle"]))}
            for it in range(args.iterations):
                sample(cand, res["motorcycles"], "motorcycle", f"m{level}", work / "m.rou.xml", it)
                sample(cand, res["others"], "other", f"o{level}", work / "o.rou.xml", it)
                merge(base_file, [work / "m.rou.xml", work / "o.rou.xml"], out / f"{level}.rou.xml")
                sim, speed, stats = simulate(net_path, cfg, out / f"{level}.rou.xml", 0, edges, work)
                tot = t.motorcycles + t.others
                ok = sum(geh(4 * sim[e], 4 * tot[e]) < 5 for e in edges)
                jammed = [e for e in edges if speed[e] < JAM_MS]
                print(f"{level} ({w}) pass {it + 1}: GEH < 5 on {ok}/{len(edges)} edges; jammed {jammed}; {stats}",
                      flush=True)
                for c, share in (("motorcycles", t.motorcycles / tot.clip(lower=1)), ("others", t.others / tot.clip(lower=1))):
                    # add the shortfall, remove the excess; never add on a jammed edge: more demand can't pass a jam,
                    # so a short jammed edge is a capacity limit of the model, reported by `check`
                    res[c] = {e: max(0.0, res[c][e] + (tot[e] - sim[e]) * share[e] * scale)
                              if sim[e] > tot[e] or speed[e] >= JAM_MS else res[c][e] for e in edges}
            print(f"{out / f'{level}.rou.xml'}", flush=True)


def md(df):
    """A DataFrame as a markdown table."""
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|---" * len(df.columns) + "|"]
                     + ["| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |"
                        for r in df.itertuples(index=False)])


def check(args):
    cfg, net_path, _, data = load(args.config)
    cal, held = target_table(args.targets)
    levels = json.loads((data / args.demand_dir / "levels.json").read_text())
    lo, hi = map(int, args.seeds.split("-"))
    wins = set(levels.values())
    cal, held = cal[cal.window.isin(wins)], held[held.window.isin(wins)]
    edges = sorted(set(cal.edge) | set(held.edge))
    rows, runs = [], []
    for level, w in levels.items():
        for name, t in (("calibration", cal), ("held-out", held)):
            t = t[t.window == w].set_index("edge")
            if name == "calibration":
                sims, speeds = [], []
                for s in range(lo, hi + 1):
                    with tempfile.TemporaryDirectory() as work:
                        flow, speed, stats = simulate(net_path, cfg, data / args.demand_dir / f"{level}.rou.xml", s, edges, work)
                    sims.append(flow)
                    speeds.append(speed)
                    runs.append({"level": level, "seed": s, **stats})
            for e in t.index:
                m = statistics.median(f[e] for f in sims)
                c = t.loc[e, "motorcycles"] + t.loc[e, "others"]
                rows.append({"level": level, "window": w, "set": name, "edge": e, "count_15min": round(c, 1),
                             "sumo_15min": m, "geh": round(geh(4 * m, 4 * c), 2),
                             "sumo_speed_ms": round(statistics.median(v[e] for v in speeds), 2)})
    df, runs = pd.DataFrame(rows), pd.DataFrame(runs)
    runs["teleport_pct"] = 100 * runs.teleports / runs.inserted.clip(lower=1)
    held_ok = (df[df.set == "held-out"].geh < 5).mean() if (df.set == "held-out").any() else math.nan
    lines = [f"# E4b calibration check ({args.config.name}, seeds {args.seeds})", "",
             f"**Held-out GEH < 5: {100 * held_ok:.0f} % of {int((df.set == 'held-out').sum())} edge-windows** "
             f"(bar ≥ 85 %); max teleports {runs.teleport_pct.max():.2f} % (bar < 1 %); "
             f"max not inserted {int(runs.waiting.max())} (bar 0).", "",
             md(df), "", md(runs), ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines))
    print("\n".join(lines[:3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "check"))
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew_wide_calib.yaml")
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--candidates", choices=("local", "fringe"), default="local",
                    help="candidate routes: local to the counted edges (default) or random trips from the net's fringe")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--windows", help="build: calibrate these windows (comma list) as levels w<HHMM> instead of low/mid/high")
    ap.add_argument("--demand-dir", default="demand", help="under the config's data dir")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else check(a)


if __name__ == "__main__":
    main()
