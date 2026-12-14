"""Answers the hub's pending route-plan requests with real routes (static free-flow costs for now).

    HUB_INGEST_URL=http://<hub tailnet IP>:8001 RETINA_INGEST_TOKEN=<token> python -m planner.hub_daemon [--once]

Replaces the hub's server/scripts/stub_planner.py: polls GET /api/plans?state=pending, PUTs a plan (and the explored wave)
for each row. Standard library only. The token is only ever sent as a header, never printed or logged.
"""
import argparse
import dataclasses
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

from planner.explored import explored_doc, routes_doc
from planner.netcfg import ROOT
from planner.routes import candidates, wave

SNAP_M = 100          # nearest edge within this distance (the hospital POI is 40-70 m off the road)
SLACK_M = 15          # other edges this much farther than the nearest are tried too
MAX_NEAR = 5
TURN_DEG = 30         # a bearing change above this is a left or right turn
NO_ROUTE = {"state": "no_route", "route": None, "actions": []}
TRAFFIC_EVERY = 10   # wall seconds between PUTs of the SUMO traffic layer (--live)


def _near(net, point):
    """Passenger edges at a {lat, lon} dict: the nearest within SNAP_M and any other within SLACK_M of it (at most
    MAX_NEAR). [] if there is none or the point is malformed."""
    try:
        x, y = net.convertLonLat2XY(float(point["lon"]), float(point["lat"]))
    except (KeyError, TypeError, ValueError):
        return []
    near = [(e, d) for e, d in sorted(net.getNeighboringEdges(x, y, SNAP_M), key=lambda ed: ed[1])
            if e.allows("passenger")]
    return [e for e, d in near if d <= near[0][1] + SLACK_M][:MAX_NEAR]


def _ends(net, costs, row):
    """(start edge, goal edge): of the edges near each point, the pair with the shortest travel time. The nearest edge
    alone can be a dead end or the wrong side of a junction (it was 543 s instead of 348 s at the bridge start)."""
    starts, goals = _near(net, row.get("position")), _near(net, row.get("destination"))
    best = None
    for g in goals:
        w = wave(net, costs, g, starts) if starts else None
        for s in starts:
            if s.getID() in w.T and (best is None or w.T[s.getID()] < best[0]):
                best = (w.T[s.getID()], s, g)
    return best[1:] if best else (None, None)


def _bearing(a, b):
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))


def steps(edges):
    """One {name, turn, at_m} per change of street name along an edge list. Unnamed edges continue the current street.
    turn: bearing change from the end of the previous edge to the start of the first edge of the new street."""
    out, at, name = [], 0.0, None
    for i, e in enumerate(edges):
        n = e.getName() or name
        if i == 0 or (n != name and e.getName()):
            turn = "straight"
            if i:
                p, s = edges[i - 1].getShape(), e.getShape()
                d = (_bearing(s[0], s[1]) - _bearing(p[-2], p[-1]) + 180) % 360 - 180
                turn = "right" if d > TURN_DEG else "left" if d < -TURN_DEG else "straight"
            step = {"name": n or "Unnamed road", "turn": turn, "at_m": round(at)}
            if out and out[-1]["at_m"] == step["at_m"]:   # a street under 0.5 m long: the next one replaces it
                step["turn"] = turn if len(out) > 1 else "straight"
                out.pop()
            out.append(step)
        name = n
        at += e.getLength()
    return out


def answer(net, costs, row, version):
    """(plan, explored) for one pending row of GET /api/plans?state=pending. Pure: no I/O."""
    start, goal = _ends(net, costs, row)
    cands = candidates(net, costs, start, goal, k=3) if start and goal else []
    if not cands:
        return {**NO_ROUTE, "version": version}, None
    doc = routes_doc(net, cands, 0)
    chosen = doc["chosen"]
    route = {**chosen, "steps": steps(cands[0].edges), "baseline_eta_s": chosen["eta_s"],
             "alternatives": doc["alternatives"]}
    plan = {"state": "planned", "version": version, "route": route, "incidents": [], "actions": []}
    explored = explored_doc(net, wave(net, costs, goal, [start]), cands[0].eta_s, plan_id=row["id"], version=version)
    return plan, explored


def answer_live(net, sim, row, version, incident=None):
    """(plan, explored, edges of the chosen route) for one pending row, answered by a LiveSim: the route is the
    easiest to clear (sim.plan's best); row["clear"] only adds the actions and shows the cleared ETA. (NO_ROUTE plan,
    None, None) if there is no route. Pure apart from calls on sim."""
    start, goal = _ends(net, sim.costs, row)
    p = sim.plan(start, goal, bool(row.get("clear"))) if start and goal else None
    if p is None:
        return {**NO_ROUTE, "version": version}, None, None
    cands, best = p["cands"], p["best"]
    shown = [dataclasses.replace(r, eta_s=q) for r, q in zip(cands, p["pred"])] if row.get("clear") else cands
    doc = routes_doc(net, shown, best, incident)
    edges = cands[best].edges
    route = {**doc["chosen"], "steps": steps(edges), "eta_s": round(p["eta_s"]),
             "baseline_eta_s": round(p["baseline_eta_s"]), "alternatives": doc["alternatives"]}
    plan = {"state": "planned", "version": version, "route": route, "incidents": doc["incidents"],
            "actions": p["actions"]}
    explored = explored_doc(net, wave(net, sim.costs, goal, [start]), p["eta_s"], plan_id=row["id"], version=version)
    return plan, explored, edges


def poll_once(http, net, costs, now_ms, answer_fn=None, on_put=None):
    """One pass over the pending rows; returns how many were answered. A non-2xx reply is logged and skipped.
    answer_fn(row, version) -> (plan, explored) replaces the static answer; on_put(row, plan) runs after each plan PUT
    the hub accepted."""
    status, rows = http("GET", "/api/plans?state=pending", None)
    if not 200 <= status < 300 or not isinstance(rows, list):
        print(f"hub_daemon: GET pending -> {status}", file=sys.stderr, flush=True)
        return 0
    n = 0
    for row in rows:
        version = now_ms()
        try:
            plan, explored = answer_fn(row, version) if answer_fn else answer(net, costs, row, version)
        except Exception as e:  # one odd request must not stop the daemon for every later one
            print(f"hub_daemon: {row.get('id')} failed ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
            continue
        status, _ = http("PUT", f"/api/plans/{row['id']}", plan)
        if not 200 <= status < 300:
            print(f"hub_daemon: PUT plan {row['id']} -> {status}", file=sys.stderr, flush=True)
            continue
        n += 1
        if on_put:
            on_put(row, plan)
        if explored is not None:
            status, _ = http("PUT", f"/api/plans/{row['id']}/explored", explored)
            if not 200 <= status < 300:
                print(f"hub_daemon: PUT explored {row['id']} -> {status}", file=sys.stderr, flush=True)
        print(f"hub_daemon: {row['id']} {plan['state']} v{version}", flush=True)
    return n


def now_iso():
    """Now as ISO 8601 with seconds and the +07:00 offset."""
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")


def _send(http, method, path, body):
    """Send one request; a non-2xx reply is printed (method, path, status only) and skipped."""
    status, _ = http(method, path, body)
    if not 200 <= status < 300:
        print(f"hub_daemon: {method} {path} -> {status}", file=sys.stderr, flush=True)


def tick(http, sim, state, wall_s, now_iso):
    """Once per loop after the sim step: the simulated ambulance's GPS fix (source "sumo") while it drives, and every
    TRAFFIC_EVERY wall seconds the SUMO traffic layer. state: {"unit": unit id or None, "case": case id or None}."""
    fix = sim.amb_fix() if sim.driving and state["unit"] else None
    if isinstance(fix, dict):
        body = {"ts": now_iso, "lat": fix["lat"], "lon": fix["lon"], "speed_kmh": fix["speed_kmh"],
                "heading": fix["heading"], "source": "sumo"}
        if state["case"]:
            body["case_id"] = state["case"]
        _send(http, "POST", f"/api/units/{state['unit']}/positions", body)
    if wall_s % TRAFFIC_EVERY == 0:
        _send(http, "PUT", "/api/trafficmap/sumo", {"generated_at": now_iso, "segments": sim.traffic_segments()})


def urllib_http(base_url, token):
    """http(method, path, body_or_None) -> (status, parsed JSON or {})."""
    headers = {"Authorization": f"Bearer {token}", "X-Retina-Caller": "planner", "Content-Type": "application/json"}

    def http(method, path, body):
        data = None if body is None else json.dumps(body, separators=(",", ":")).encode()
        req = urllib.request.Request(base_url.rstrip("/") + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}
    return http


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=ROOT / "config/huachiew_wide.yaml")
    ap.add_argument("--once", action="store_true", help="answer what is pending now, then stop")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--live", action="store_true",
                    help="answer from a running SUMO world: the simulated ambulance drives each answered leg")
    ap.add_argument("--level", default="mid", help="--live: demand level")
    ap.add_argument("--seed", type=int, default=0, help="--live: SUMO seed")
    ap.add_argument("--incident", default="none",
                    help="--live: none, route1, corridor or comma-separated edge ids (as sim.run)")
    ap.add_argument("--speed", type=int, default=1, help="--live: sim seconds per loop (>= 1)")
    ap.add_argument("--twin-port", type=int, default=0,
                    help="--live: serve the 3D viewer's feed (planner/twin_feed.py) on 127.0.0.1:PORT")
    args = ap.parse_args(argv)
    if args.speed < 1:
        ap.error("--speed must be >= 1")
    if args.twin_port and not args.live:
        ap.error("--twin-port needs --live")
    url, token = os.environ.get("HUB_INGEST_URL"), os.environ.get("RETINA_INGEST_TOKEN")
    if not url or not token:
        raise SystemExit("set HUB_INGEST_URL (http://<hub tailnet IP>:8001) and RETINA_INGEST_TOKEN")
    import sumolib
    from planner.costs import Costs
    from planner.netcfg import load
    _, net_path, poi_path, data = load(args.config)
    net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
    costs = Costs.static(net)
    http = urllib_http(url, token)
    if args.live:
        return _main_live(args, net, net_path, poi_path, data, http)
    while True:
        try:
            n = poll_once(http, net, costs, lambda: int(time.time() * 1000))
        except (urllib.error.URLError, OSError) as e:
            if args.once:
                raise SystemExit(f"hub_daemon: the hub did not answer ({type(e).__name__})")
            print(f"hub_daemon: the hub did not answer ({type(e).__name__}); trying again", file=sys.stderr, flush=True)
            n = 0
        if args.once:
            return n
        time.sleep(args.interval)


def _main_live(args, net, net_path, poi_path, data, http):
    from planner.corridor import route_from_shape, route_shape
    from planner.costs import Costs
    from planner.live import LiveSim
    from planner.routes import best_path
    from sim.incident import Incident, resolve
    from sim.run import route_model
    corridor = route_from_shape(net, route_shape(poi_path))
    links = route_model(net, corridor)[1]
    route1 = best_path(net, Costs.static(net), corridor[0], corridor[-1]) if args.incident == "route1" else None
    incident_edges = resolve(net, args.incident, corridor, route1, links)
    info = Incident(net, incident_edges).info
    feed = server = None
    if args.twin_port:  # the viewer reads the daemon's own SUMO: vehicles are subscribed after every (re)start
        from planner.twin_feed import TwinFeed, TwinSim, junction
        sim = TwinSim(net, net_path, data / f"demand/{args.level}.rou.xml", args.seed, incident_edges=incident_edges)
        sim.junction = junction(net)
    else:
        sim = LiveSim(net, net_path, data / f"demand/{args.level}.rou.xml", args.seed, incident_edges=incident_edges)
    try:
        sim.start()
        if args.twin_port:
            from planner.twin_feed import plan_doc, serve
            feed = TwinFeed(net, sim, data / "buildings.geojson")
            feed.publish()
            server = serve(feed, args.twin_port)
            print(f"hub_daemon: twin feed on http://127.0.0.1:{args.twin_port}/", flush=True)
        print(f"hub_daemon: live SUMO ready at t={sim.now:.0f}, incident "
              f"{' '.join(e.getID() for e in incident_edges) or 'none'}", flush=True)
        state, last, wall_s = {"unit": None, "case": None}, {}, 0

        def answer_fn(row, version):
            plan, last["explored"], last["edges"] = answer_live(net, sim, row, version, info)
            return plan, last["explored"]

        def on_put(row, plan):
            if plan["state"] != "planned":
                return
            if feed:
                feed.set_plan(plan_doc(net, row, plan, last["explored"], incident_edges))
            try:
                sim.drive(last["edges"], bool(row.get("clear")))
            except Exception as e:  # the plan is already answered; a sim hiccup must not stop the daemon
                print(f"hub_daemon: {row.get('id')} drive failed ({type(e).__name__}: {e})", file=sys.stderr,
                      flush=True)
                return
            state["unit"], state["case"] = row.get("unit_id"), row.get("case_id")

        n = 0
        while True:
            t0 = time.monotonic()
            for _ in range(args.speed):
                sim.step()
            try:
                n = poll_once(http, net, sim.costs, lambda: int(time.time() * 1000), answer_fn, on_put)
                tick(http, sim, state, wall_s, now_iso())
            except (urllib.error.URLError, OSError) as e:
                if args.once:
                    raise SystemExit(f"hub_daemon: the hub did not answer ({type(e).__name__})")
                print(f"hub_daemon: the hub did not answer ({type(e).__name__}); trying again", file=sys.stderr,
                      flush=True)
            if feed:
                try:
                    feed.publish()
                except Exception as e:  # the viewer is optional; it must not stop the planner
                    print(f"hub_daemon: twin frame failed ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
                if wall_s % 60 == 0 and feed.step_ms:
                    print(f"hub_daemon: twin frame {sum(feed.step_ms) / len(feed.step_ms):.1f} ms mean over "
                          f"{len(feed.step_ms)} loops", flush=True)
            wall_s += 1
            if args.once:
                return n
            time.sleep(max(0.0, args.interval - (time.monotonic() - t0)))
    finally:
        if server:
            server.should_exit = True
        sim.close()


if __name__ == "__main__":
    main()
