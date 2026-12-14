"""One planning case, looked at closely: what each candidate route would cost and why, with and without the exit
model, and (optionally) the measured trip when one candidate is driven with clearing. For choosing and checking the
demo's example (E5 in docs/RESULTS.md at the repo root).

    python -m sim.case --config config/huachiew_wide_calib.yaml --level high --seed 138 --start 936228385#6 --t 813
    python -m sim.case ... --drive 2 --drive-exit-model --out data/video/case_drive2.json

The world is a planner.live.LiveSim brought to SUMO time --t with the config's measured signals and sumo_args: the same
state as `sim.run --seed S` at that time (same command line, same seed), so two calls with the same arguments see the
same traffic. At --t it plans twice on that one state: today's planner and the exit model (planner_x). The usual
route (fastest at free flow) is a candidate, as in sim.run. --drive K then drives candidate K (index in the printed
list) with clearing and reports the measured trip; candidates are the same in both plans, only their scores differ.
"""
import argparse
import json
import tempfile
from pathlib import Path

import sumolib

from planner.corridor import route_from_shape, route_shape
from planner.live import LiveSim
from planner.netcfg import ROOT, load
from planner.routes import via_names
from sim import real_signals
from sim.run import CAP

MAX_TRIP_S = 1800


def plan_both(sim, start, goal):
    """(plan without the exit model, plan with it) on the current state; plan() only reads."""
    out = []
    for x in (False, True):
        sim.exit_model = x
        out.append(sim.plan(start, goal, True))
    return out


def summary(p2, p3):
    """Rows per candidate: names, length, ETAs and the worst junction of each plan."""
    rows = []
    for i, r in enumerate(p2["cands"]):
        row = {"i": i, "via": via_names(r.edges)[:4], "length_m": round(r.length_m), "usual": i == p2["usual"],
               "live_eta_s": round(r.eta_s, 1), "edges": [e.getID() for e in r.edges]}
        for name, p in (("v2", p2), ("x", p3)):
            worst = max(p["why"][i], key=lambda w: w["delay_s"], default=None)
            row[name] = {"pred_s": round(p["pred"][i], 1), "chosen": i == p["best"], "worst": worst,
                         "why": p["why"][i]}
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew_wide_calib.yaml")
    ap.add_argument("--level", default="mid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", help="start edge id (default: the config's camera route, which is then the usual route, "
                                    "as in the E1 runs)")
    ap.add_argument("--goal", help="goal edge id (default: the end of the config's route, Hua Chiew)")
    ap.add_argument("--t", type=float, required=True, help="SUMO time of the plan (E3 runs plan at depart - 1)")
    ap.add_argument("--drive", type=int, help="drive this candidate with clearing and measure the trip")
    ap.add_argument("--drive-exit-model", action="store_true", help="--drive: the controller uses the exit model")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cfg, net_path, poi_path, data = load(a.config)
    net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
    corridor = route_from_shape(net, route_shape(poi_path))
    start = net.getEdge(a.start) if a.start else corridor[0]
    goal = net.getEdge(a.goal) if a.goal else corridor[-1]
    with tempfile.TemporaryDirectory() as tmp:
        args = real_signals.extra_args(cfg, net, a.seed, Path(tmp) / "signals.add.xml", CAP)
        sim = LiveSim(net, net_path, data / f"demand/{a.level}.rou.xml", a.seed, warmup_s=a.t, restart_s=10 ** 9,
                      sumo_args=args, usual=True if a.start else corridor)
        try:
            sim.start()
            p2, p3 = plan_both(sim, start, goal)
            doc = {"config": a.config.name, "level": a.level, "seed": a.seed, "start": start.getID(),
                   "corridor": not a.start,
                   "goal": goal.getID(), "t": sim.now, "candidates": summary(p2, p3)}
            for r in doc["candidates"]:
                w2, w3 = r["v2"]["worst"], r["x"]["worst"]
                print(f"[{r['i']}] {'USUAL ' if r['usual'] else ''}{' > '.join(r['via'])}  {r['length_m']} m  "
                      f"live {r['live_eta_s']} s | v2 {r['v2']['pred_s']} s{' *' if r['v2']['chosen'] else ''}"
                      f" | x {r['x']['pred_s']} s{' *' if r['x']['chosen'] else ''}")
                for name, w in (("v2", w2), ("x", w3)):
                    if w and w["delay_s"] >= 5:
                        print(f"      {name} worst: signal {w['cp'] + 1}: {w['queue_veh']} veh in {w['lanes']} lane(s), "
                              f"room beyond {w['exit_free_veh']}, drains {w['exit_rate_vps']} veh/s, needs "
                              f"{w['clear_s']} s, reached in {w['reach_s']} s: +{w['delay_s']} s ({w['reason']})")
            if a.drive is not None:
                sim.exit_model = a.drive_exit_model
                t0 = sim.now
                sim.drive(p2["cands"][a.drive].edges, True)
                while sim.driving and sim.now - t0 < MAX_TRIP_S:
                    sim.step()
                doc["drive"] = {"candidate": a.drive, "exit_model": a.drive_exit_model,
                                "trip_s": None if sim.driving else sim.now - t0}
                print("drive", doc["drive"])
        finally:
            sim.close()
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
