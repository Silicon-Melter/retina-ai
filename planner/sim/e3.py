"""E3: does the saving hold for other start points and departure times?

    python -m sim.e3 plan                      # pick the trips once; writes config/e3_trips.json (commit it)
    python -m sim.e3 run --levels low,mid,high --incidents none --jobs 8
    python -m sim.e3 score --levels low,mid,high --incidents none,route1
    (a second, fresh set of trips: plan --trips config/e6_trips.json --plan-seed 1 --seed-base 300, then --trips ...)
    E7, patients spread over the net, a trip to every hospital within 2.5 km by road: plan --hospitals config/huachiew_hospitals.json --trips config/e7_trips.json
    --seed-base 500, then run/score with --trips config/e7_trips.json (each trip carries its own goal edge).

A trip is (start edge, departure s, seed). The 20 starts are primary-tertiary road edges 1.5-4 km (straight line)
from the hospital and at least 300 m apart, in random order from a fixed seed; each gets 3 trips with their own seed
and a departure drawn from 800-1400 s. Every mode drives to the config's goal; the "usual route" (`none`, `naive`,
`planner_fixed`, and the planner's corridor candidate) is the fastest route at free flow, and `route1` blocks its
middle. Pass bar (set 2026-11-25, before the runs): in every cell the planner's saving is > 0 on >= 90 % of trips
against both ends of today (`none` and `naive`). Savings against the other baselines are reported, not gated (the
planner ties `planner_fixed` whenever it keeps the usual route).
"""
import argparse
import json
import math
import random
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import sumolib

from planner.corridor import route_from_shape, route_shape
from planner.costs import Costs
from planner.netcfg import load
from planner.routes import best_path, wave
from sim.demand import ROAD_TYPES
from sim.paired import boot_ci
from sim.run import CAP, ROOT, run_id

TRIPS = ROOT / "config/e3_trips.json"
MODES = ("none", "naive", "shortest", "planner_noclear", "planner_fixed", "planner")
N_STARTS, PER_START, DEPART = 20, 3, (800, 1400)
DIST_M, APART_M, MIN_EDGE_M = (1500, 4000), 300, 30
GATED = ("none", "naive")


def mid_xy(e):
    (x0, y0), (x1, y1) = e.getFromNode().getCoord(), e.getToNode().getCoord()
    return (x0 + x1) / 2, (y0 + y1) / 2


def starts(net, goal, n=N_STARTS, seed=0, dist_m=DIST_M, apart_m=APART_M):
    """n start edges: main-road edges dist_m from goal (straight line), apart_m from each other, with a route to goal."""
    gx, gy = mid_xy(goal)
    pool = sorted((e for e in net.getEdges() if e.getType() in ROAD_TYPES and e.allows("passenger")
                   and e.getLength() >= MIN_EDGE_M and dist_m[0] <= math.dist(mid_xy(e), (gx, gy)) <= dist_m[1]),
                  key=lambda e: e.getID())
    random.Random(seed).shuffle(pool)
    static, out = Costs.static(net), []
    for e in pool:
        if len(out) == n:
            break
        if all(math.dist(mid_xy(e), mid_xy(o)) >= apart_m for o in out) and best_path(net, static, e, goal):
            out.append(e)
    return out


def spread_starts(net, goals, cells=(5, 4), seed=0, min_route_m=1000):
    """E7: one start per cell of a cols x rows grid over the net's box (patients spread over the whole area; empty
    cells are skipped), each a main-road edge. The goals take turns in a shuffled order, so every goal gets a trip;
    a start takes the next goal in turn that it can reach by a free-flow route >= min_route_m.
    Returns [(start edge, goal edge)]."""
    static, rnd = Costs.static(net), random.Random(seed)
    waves = {g.getID(): wave(net, static, g) for g in goals}
    (x0, y0), (x1, y1) = net.getBBoxXY()
    pool = sorted((e for e in net.getEdges() if e.getType() in ROAD_TYPES and e.allows("passenger")
                   and e.getLength() >= MIN_EDGE_M), key=lambda e: e.getID())
    rnd.shuffle(pool)
    turn = list(goals)
    rnd.shuffle(turn)
    out, cw, ch = [], (x1 - x0) / cells[0], (y1 - y0) / cells[1]
    for j in range(cells[1]):
        for i in range(cells[0]):
            done = False
            for e in pool:
                x, y = mid_xy(e)
                if done or not (x0 + i * cw <= x < x0 + (i + 1) * cw and y0 + j * ch <= y < y0 + (j + 1) * ch):
                    continue
                for g in list(turn):
                    if e.getID() not in waves[g.getID()].T:
                        continue
                    p = best_path(net, static, e, g)
                    if p and sum(x.getLength() for x in p) >= min_route_m:
                        out.append((e, g))
                        turn.remove(g)
                        turn.append(g)  # this goal goes to the back of the turn
                        done = True
                        break
    return out


def reach_pairs(net, start_edges, goals, reach_m=2500, min_m=500):
    """E7: (start, goal) for every goal whose free-flow route from the start is min_m..reach_m long; a start with
    none in reach keeps its nearest goal (by route length)."""
    static, out = Costs.static(net), []
    for e in start_edges:
        lens = []
        for g in goals:
            p = best_path(net, static, e, g)
            if p:
                lens.append((sum(x.getLength() for x in p), g))
        near = [g for m, g in lens if min_m <= m <= reach_m]
        out += [(e, g) for g in near] or [(e, min(lens, key=lambda t: t[0])[1])]
    return out


def trips(start_ids, per_start=PER_START, seed=0, depart=DEPART, base=100):
    """[{start, depart, seed}]: per_start trips per start, each with its own traffic seed (from base) and departure."""
    rnd = random.Random(seed)
    return [{"start": s, "depart": rnd.randint(*depart), "seed": base + per_start * k + j}
            for k, s in enumerate(start_ids) for j in range(per_start)]


def rid(mode, level, trip, incident):
    return run_id(mode, level, trip["seed"], incident, fixed_end=True, start=trip["start"], depart=trip["depart"],
                  goal=trip.get("goal"))


def trip_s(metrics, trip):
    """Trip s; a run that never arrived counts as CAP - departure (censored)."""
    t = metrics["amb_trip_s"]
    return CAP - trip["depart"] if t is None else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "run", "score"))
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew_wide.yaml")
    ap.add_argument("--levels", default="mid")
    ap.add_argument("--incidents", default="none")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--treatment", default="planner", help="score: the mode compared with the baselines (MODES[:-1], "
                    "plus planner when the treatment is another mode, e.g. planner_x)")
    ap.add_argument("--out", type=Path, help="score: default <data>/reports/e3_<date>.md")
    ap.add_argument("--trips", type=Path, default=TRIPS, help="the trip file (plan writes it)")
    ap.add_argument("--plan-seed", type=int, default=0, help="plan: seed of the start and departure draws")
    ap.add_argument("--seed-base", type=int, default=100, help="plan: first traffic seed of the trips")
    ap.add_argument("--hospitals", type=Path, help="plan (E7): hospitals file; starts spread over the net, the "
                    "hospitals take turns as the goal")
    ap.add_argument("--reach-m", type=float, default=2500, help="plan (E7): a trip to every hospital within this "
                    "free-flow route length of each start")
    args = ap.parse_args()
    _, net_path, poi, data = load(args.config)

    if args.cmd == "plan" and args.hospitals:
        net = sumolib.net.readNet(str(net_path))
        hs = [h for h in json.loads(args.hospitals.read_text(encoding="utf-8"))["hospitals"] if h["edge"]]
        name = {}
        for h in hs:  # hospitals that share an entrance edge share a goal
            name[h["edge"]] = name[h["edge"]] + " / " + h["name"] if h["edge"] in name else h["name"]
        goals = [net.getEdge(k) for k in name]
        ss = [e for e, _ in spread_starts(net, goals, seed=args.plan_seed)]
        pairs = reach_pairs(net, ss, goals, reach_m=args.reach_m)  # every hospital in reach of each patient
        rnd = random.Random(args.plan_seed)
        tr = [{"start": e.getID(), "goal": g.getID(), "depart": rnd.randint(*DEPART), "seed": args.seed_base + k}
              for k, (e, g) in enumerate(pairs)]
        args.trips.write_text(json.dumps({"hospitals": name, "starts": [
            {"edge": e.getID(), "name": e.getName(), "lonlat": [round(v, 6) for v in net.convertXY2LonLat(*mid_xy(e))],
             "goal": g.getID(), "hospital": name[g.getID()]} for e, g in pairs], "reach_m": args.reach_m, "trips": tr},
            indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{len(ss)} starts, {len(pairs)} trips to {len({g.getID() for _, g in pairs})} hospital entrances -> {args.trips}")
        return
    if args.cmd == "plan":
        net = sumolib.net.readNet(str(net_path))
        goal = route_from_shape(net, route_shape(poi))[-1]
        ss = starts(net, goal, seed=args.plan_seed)
        args.trips.write_text(json.dumps({"goal": goal.getID(), "starts": [
            {"edge": e.getID(), "name": e.getName(), "lonlat": [round(v, 6) for v in net.convertXY2LonLat(*mid_xy(e))],
             "dist_m": round(math.dist(mid_xy(e), mid_xy(goal)))} for e in ss],
            "trips": trips([e.getID() for e in ss], seed=args.plan_seed, base=args.seed_base)},
            indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{len(ss)} starts -> {args.trips}")
        return

    plan = json.loads(args.trips.read_text(encoding="utf-8"))["trips"]
    cells = [(inc, lv) for inc in args.incidents.split(",") for lv in args.levels.split(",")]
    if args.cmd == "run":
        def one(job):
            (inc, lv), m, tr = job
            if (data / "runs" / rid(m, lv, tr, inc) / "metrics.json").exists():
                return
            cmd = [sys.executable, "-W", "ignore", "-m", "sim.run", "--config", str(args.config), "--mode", m,
                   "--level", lv, "--seed", str(tr["seed"]), "--incident", inc, "--fixed-end",
                   f"--start={tr['start']}", "--depart", str(tr["depart"])] + ([f"--goal={tr['goal']}"] if tr.get("goal") else [])
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if r.returncode:
                print("FAIL", " ".join(cmd[4:]), r.stderr[-300:], flush=True)
        jobs = [(c, m, tr) for c in cells for m in args.modes.split(",") for tr in plan]
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(one, jobs))
        return

    def load_trips(m, inc, lv):
        return [trip_s(json.loads((data / "runs" / rid(m, lv, tr, inc) / "metrics.json").read_text()), tr)
                for tr in plan]
    lines = [f"# E3 {date.today()}: {len(plan)} trips ({len({t['start'] for t in plan})} starts), {args.config.name}",
             "", "Saving = baseline trip - planner trip (s), per trip. Gate: saving > 0 on >= 90 % of trips vs "
             + " and ".join(f"`{b}`" for b in GATED) + ".", "",
             "| incident | level | baseline | baseline trip median s | planner trip median s | median saving s [95% CI] "
             "| median saving % | trips with saving > 0 | trips worse by > 10 % | no arrival base / planner | gate |",
             "|---" * 11 + "|"]
    treat = args.treatment
    baselines = MODES[:-1] if treat == "planner" else (*MODES[:-1], "planner")
    for inc, lv in cells:
        pt = load_trips(treat, inc, lv)
        pna = sum(json.loads((data / "runs" / rid(treat, lv, tr, inc) / "metrics.json").read_text())["amb_trip_s"]
                  is None for tr in plan)
        for b in baselines:
            bt = load_trips(b, inc, lv)
            bna = sum(json.loads((data / "runs" / rid(b, lv, tr, inc) / "metrics.json").read_text())["amb_trip_s"]
                      is None for tr in plan)
            d = [x - y for x, y in zip(bt, pt)]
            lo, hi = boot_ci(d)
            win = sum(x > 0 for x in d) / len(d)
            worse = sum(y > 1.1 * x for x, y in zip(bt, pt))
            gate = ("PASS" if win >= 0.9 else "FAIL") if b in GATED else ""
            lines.append(f"| {inc} | {lv} | {b} | {statistics.median(bt):.0f} | {statistics.median(pt):.0f} "
                         f"| {statistics.median(d):.0f} [{lo:.0f}, {hi:.0f}] "
                         f"| {statistics.median(100 * x / b_ for x, b_ in zip(d, bt)):.0f} "
                         f"| {100 * win:.0f} % | {worse} | {bna} / {pna} | {gate} |")
    out = args.out or data / f"reports/e3_{date.today()}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
