"""The 3D twin with one planned ambulance trip, without the hub: for recording the demo (MP4 fallbacks) and rehearsing.

    python -m planner.twin_demo [--config config/huachiew_wide_calib.yaml] [--level high] [--seed 0] [--port 8097]
        [--case data/video/case.json] [--exit-model] [--manual] [--incident none]
    curl -X POST 127.0.0.1:8097/demo/request     # plan now (start -> goal), show the plan, drive it with clearing
    curl -X POST "127.0.0.1:8097/demo/step?n=1"   # --manual: advance n sim seconds (the recorder's clock)
    curl 127.0.0.1:8097/demo/state

The same SUMO world, planner and viewer as `planner.hub_daemon --live --twin-port` (TwinSim, twin_feed), with the
config's measured signals and sumo_args (sublanes), and nothing is sent anywhere; 127.0.0.1 only. --case: a
sim.case JSON (level, seed, start, goal, t): the world is that case's (same seed), it starts about --lead s before
the case's time (on a live-cost update step, so the plan equals sim.case's) and plans by itself at that time. The /plan document shows every candidate with its per-junction
breakdown (`why`, planner.choose.explain) and marks the usual route.
"""
import argparse
import json
import math
import threading
import time
from pathlib import Path

import sumolib
import traci
import uvicorn

from planner.choose import inputs
from planner.explored import _polyline, explored_doc
from planner.netcfg import ROOT, load
from planner.routes import via_names, wave
from planner.twin_feed import HOST, TwinFeed, TwinSim, _lonlat, create_app, junction
from sim import real_signals
from sim.run import CAP, COSTS_EVERY


def demo_doc(net, p, explored, incident_edges=(), plan_id="demo-1"):
    """The viewer's /plan document for LiveSim.plan's result p: twin_feed.plan_doc's keys, with every candidate as a
    route (chosen first, then by predicted ETA), each with its junction rows (`why`), `usual` and `live_eta_s`."""
    cands, pred, best = p["cands"], p["pred"], p["best"]
    order = [best] + sorted((i for i in range(len(cands)) if i != best), key=pred.__getitem__)
    routes = [{"path": _lonlat(_polyline(net, cands[i].edges)), "eta_s": round(pred[i]),
               "live_eta_s": round(cands[i].eta_s), "distance_m": round(cands[i].length_m),
               "via": via_names(cands[i].edges)[:3], "chosen": i == best, "usual": i == p["usual"],
               "why": p["why"][i]} for i in order]
    incident = [[[round(v, 6) for v in net.convertXY2LonLat(x, y)] for x, y in e.getShape()] for e in incident_edges]
    return {"id": plan_id, "leg": "to_hospital", "eta_s": round(p["eta_s"]),
            "baseline_eta_s": round(p["baseline_eta_s"]), "clear": True, "explored": explored, "routes": routes,
            "actions": p["actions"], "incident": incident}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew_wide_calib.yaml")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--level", default="mid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--incident", default="none", help="none, route1, corridor or comma-separated edge ids")
    ap.add_argument("--case", type=Path, help="a sim.case JSON: its level, seed, start, goal and time")
    ap.add_argument("--lead", type=float, default=60, help="--case: start this many s before the case's time")
    ap.add_argument("--exit-model", action="store_true", help="plan and clear with the exit model (planner_x)")
    ap.add_argument("--manual", action="store_true", help="advance only on POST /demo/step (for the recorder)")
    ap.add_argument("--drive-candidate", type=int, help="drive this route of the /plan list (0 = chosen) instead of "
                                                        "the chosen one: the paired run of a rejected route")
    ap.add_argument("--buildings", type=Path, default=ROOT / "data/wide/buildings.geojson")
    args = ap.parse_args(argv)
    from planner.corridor import route_from_shape, route_shape
    from planner.costs import Costs
    from planner.hub_daemon import _ends
    from planner.routes import best_path
    from sim.incident import resolve
    from sim.run import route_model
    cfg, net_path, poi_path, data = load(args.config)
    net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
    corridor = route_from_shape(net, route_shape(poi_path))
    case = json.loads(args.case.read_text()) if args.case else None
    level, seed = (case["level"], case["seed"]) if case else (args.level, args.seed)
    links = route_model(net, corridor)[1]
    route1 = best_path(net, Costs.static(net), corridor[0], corridor[-1]) if args.incident == "route1" else None
    incident_edges = resolve(net, args.incident, corridor, route1, links)
    data.mkdir(parents=True, exist_ok=True)
    sumo_args = real_signals.extra_args(cfg, net, seed, data / "twin_signals.add.xml", CAP)
    sim = TwinSim(net, net_path, data / f"demand/{level}.rou.xml", seed, incident_edges=incident_edges,
                  warmup_s=COSTS_EVERY * ((case["t"] - args.lead) // COSTS_EVERY) if case else 600,
                  restart_s=10 ** 9,
                  sumo_args=sumo_args, usual=corridor if case and case.get("corridor") else True,
                  exit_model=args.exit_model)
    sim.junction = junction(net)
    asked, steps = threading.Event(), threading.Semaphore(0)
    done = threading.Condition()
    state = {"t": None, "vehicles": 0, "teleports": 0, "planned_t": None, "arrived_t": None, "eta_s": None, "hot": None}
    try:
        sim.start()
        state["t"] = sim.now
        feed = TwinFeed(net, sim, args.buildings)
        feed.publish()
        app = create_app(feed)

        @app.post("/demo/request")
        def request():
            asked.set()
            return {"ok": True}

        @app.post("/demo/step")
        def step(n: int = 1):
            for _ in range(n):
                steps.release()
            with done:
                target = state["t"] + n
                done.wait_for(lambda: state["t"] is not None and state["t"] >= target, timeout=60 * n)
            return state

        @app.get("/demo/state")
        def get_state():
            return state
        for _ in range(3):
            app.router.routes.insert(0, app.router.routes.pop())  # before the static mount at "/"
        server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=args.port, log_level="warning"))
        threading.Thread(target=server.run, daemon=True).start()
        print(f"twin_demo: http://127.0.0.1:{args.port}/ ready at sim t={sim.now:.0f}, level {level}, seed {seed}"
              + (f"; plans at t={case['t']:.0f}" if case else "; POST /demo/request to plan"), flush=True)
        while True:
            t0 = time.monotonic()
            if args.manual:
                steps.acquire()
            sim.step()
            state["teleports"] += traci.simulation.getStartingTeleportNumber()
            if asked.is_set() or (case and state["planned_t"] is None and sim.now >= case["t"]):
                asked.clear()
                if case:  # as sim.case: the live costs are refreshed at the planning time itself
                    start, goal = net.getEdge(case["start"]), net.getEdge(case["goal"])
                    sim.costs = Costs.from_traci(net, sim.costs)
                else:
                    (lat0, lon0), (lat1, lon1) = cfg["start"], cfg["goal"]
                    start, goal = _ends(net, sim.costs, {"position": {"lat": lat0, "lon": lon0},
                                                         "destination": {"lat": lat1, "lon": lon1}})
                p = sim.plan(start, goal, True) if start and goal else None
                if p and not sim.exit_model:  # the room beyond each junction is shown as a measured fact, though the
                    for r, rows in zip(p["cands"], p["why"]):  # plan (without the exit model) does not use it
                        _, _, ins = inputs(net, r, sim.costs.tt, exit_model=True)
                        for row, c in zip(rows, ins):
                            row["exit_free_veh"] = None if math.isinf(c.exit_free) else round(c.exit_free, 1)
                            row["exit_rate_vps"] = None if math.isinf(c.exit_rate) else round(c.exit_rate, 2)
                if p:
                    explored = explored_doc(net, wave(net, sim.costs, goal, [start]), p["eta_s"], plan_id="demo-1",
                                            version=1)
                    doc = demo_doc(net, p, explored, incident_edges)
                    feed.set_plan(doc)
                    drive = p["best"]
                    if args.drive_candidate:  # the /plan list's order: chosen first, then by predicted ETA
                        order = [p["best"]] + sorted((i for i in range(len(p["cands"])) if i != p["best"]),
                                                     key=p["pred"].__getitem__)
                        drive = order[args.drive_candidate]
                    sim.drive(p["cands"][drive].edges, True)
                    state.update(planned_t=sim.now, eta_s=round(p["eta_s"]), arrived_t=None)
                    print(f"twin_demo: planned at t={sim.now:.0f}: candidate {p['best']} of {len(p['cands'])}, "
                          f"ETA {p['eta_s']:.0f} s; usual route = candidate {p['usual']}", flush=True)
                else:
                    print("twin_demo: no route", flush=True)
            if state["planned_t"] is not None and state["arrived_t"] is None and not sim.driving:
                state["arrived_t"] = sim.now
                print(f"twin_demo: arrived at t={sim.now:.0f}, trip {sim.now - state['planned_t']:.0f} s", flush=True)
            feed.publish()
            frame, _ = feed.latest()
            cells = {}  # the busiest ~110 m cell, for the recorder's street-level shot
            for v in frame["vehicles"]:
                cells.setdefault((round(v[2], 3), round(v[3], 3)), []).append(v)
            top = max(cells.values(), key=len) if cells else []  # hot = the mean position of its vehicles
            events = [list(e[:3]) for e in getattr(sim.ctrl, "log", [])] or state.get("events", [])
            with done:
                state.update(t=sim.now, vehicles=len(frame["vehicles"]), events=events,
                             hot=[sum(v[i] for v in top) / len(top) for i in (2, 3)] if cells else None)
                done.notify_all()
            if int(sim.now) % 60 == 0:
                print(f"twin_demo: t={sim.now:.0f}, {state['vehicles']} vehicles on screen, "
                      f"{state['teleports']} teleports so far", flush=True)
            if not args.manual:
                time.sleep(max(0.0, 1.0 - (time.monotonic() - t0)))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
