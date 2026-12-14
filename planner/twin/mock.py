"""Mock-up twin of the KMITL level crossing (site 9001): plain SUMO traffic, a scripted train and barriers, no camera.

    python -m twin.mock [--config config/site_9001_mock.yaml] [--port 8097] [--hz 10] [--seed 0]

The traffic is made up: the site's background trips plus a flow each way over the crossing
(`crossing.flow_vps`, vehicles a second per direction). SUMO steps 1/hz s and every step is a frame, so the viewer's
interpolation shows smooth driving. Every `crossing.train_every_s` [min, max] s a train runs along the nearest track
(alternating directions): the crossing signals (`tls_set_net` in the config) turn the movements onto the crossing
yellow, then red, `warn_s` before the train reaches the road, and back to the junction's own rules (program "off")
`after_s` after its last car has passed. The frame carries `train` (cars as [lon, lat, angle]) and `barrier` (down or
not); the scene carries `crossing.arms` (where the barrier arms are drawn). Same web app and frame format as
twin.server (127.0.0.1 unless --host); POST /observations is accepted and ignored. --manual: the sim advances only on
POST /demo/step?n=N (N frames); GET /demo/state gives t, the barrier and the next train's time (twin.mock_video).
"""
import argparse
import json
import logging
import math
import random
import threading
import time
from collections import deque
from pathlib import Path

import sumolib
import traci
import traci.constants as tc
import uvicorn

from planner.netcfg import ROOT, load
from twin.server import HOST, build_frame, build_scene, create_app

log = logging.getLogger("twin.mock")
CAR_M, GAP_M = 20.0, 1.2  # one train car and the gap to the next
RADIUS_M = 900            # vehicles sent to the viewer: within this of the crossing
RESTART_S = 3300          # the background demand runs out after this (as planner.live)
MIX = (("car", 0.7), ("motorcycle", 0.26), ("truck", 0.03), ("bus", 0.01))  # the demand's vTypeDistribution


class Track:
    """One railway track as net x, y with its distance along, and where it crosses the road (s_cross)."""

    def __init__(self, pts, cross_xy):
        self.pts = pts
        self.cum = [0.0]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            self.cum.append(self.cum[-1] + math.hypot(x1 - x0, y1 - y0))
        self.s_cross, self.dist = min(((s, d) for s, d in (self._project(cross_xy, i) for i in range(len(pts) - 1))),
                                      key=lambda p: p[1])

    def _project(self, p, i):
        (x0, y0), (x1, y1) = self.pts[i], self.pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        f = max(0.0, min(1.0, ((p[0] - x0) * dx + (p[1] - y0) * dy) / (dx * dx + dy * dy or 1)))
        return self.cum[i] + f * math.hypot(dx, dy), math.hypot(x0 + f * dx - p[0], y0 + f * dy - p[1])

    def at(self, s):
        """(x, y, heading in degrees clockwise from north) at distance s along the track."""
        s = max(0.0, min(self.cum[-1], s))
        i = max(0, min(len(self.pts) - 2, next((k for k, c in enumerate(self.cum) if c > s), len(self.cum)) - 1))
        (x0, y0), (x1, y1) = self.pts[i], self.pts[i + 1]
        seg = self.cum[i + 1] - self.cum[i] or 1
        f = (s - self.cum[i]) / seg
        return x0 + f * (x1 - x0), y0 + f * (y1 - y0), math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360


class Train:
    """A scripted train: its front runs from approach_m before the crossing to past_m after it at speed_ms; sign -1 runs
    the track backwards."""

    def __init__(self, track, sign, t0, c):
        self.track, self.sign, self.t0 = track, sign, t0
        self.v, self.n = c["train_speed_ms"], c["train_cars"]
        self.length = self.n * CAR_M + (self.n - 1) * GAP_M
        self.start = c["approach_m"]                    # front's distance before the crossing at t0
        self.end_s = self.start + self.length + c["past_m"]

    def front(self, t):
        """Distance the front has run since t0 (m)."""
        return (t - self.t0) * self.v

    def arrive_t(self):
        return self.t0 + self.start / self.v

    def clear_t(self):                                  # its last car is past the road
        return self.t0 + (self.start + self.length + 8) / self.v

    def done(self, t):
        return self.front(t) > self.end_s

    def cars(self, t):
        """Each car's centre and heading as (x, y, angle)."""
        out, run = [], self.front(t)
        for k in range(self.n):
            mid = run - k * (CAR_M + GAP_M) - CAR_M / 2     # along the run, from the start point
            s = self.track.s_cross + self.sign * (mid - self.start)
            x, y, h = self.track.at(s)
            out.append((x, y, h if self.sign > 0 else (h + 180) % 360))
        return out


class MockTwin:
    def __init__(self, cfg_path, level="mid", seed=0, hz=10.0, warmup_s=300, manual=False):
        cfg, net_path, _, data = load(cfg_path)
        self.cfg, self.data, self.net_path = cfg, data, net_path
        self.net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
        self.demand = data / "demand" / f"{level}.rou.xml"
        self.hz, self.seed, self.warmup_s = hz, seed, warmup_s
        self.rng = random.Random(seed)
        c = self.c = cfg["crossing"]
        self.cross_edges = set(c["edges"])
        self.tls = list(cfg["build"]["tls_set_net"])
        lat, lon = c["latlon"]
        self.cross_xy = self.net.convertLonLat2XY(lon, lat)
        rails = json.loads((ROOT / cfg["rail"]).read_text(encoding="utf-8"))["tracks"]
        tracks = sorted((Track([self.net.convertLonLat2XY(*p) for p in t], self.cross_xy) for t in rails),
                        key=lambda tr: tr.dist)
        self.tracks = [tr for tr in tracks if tr.dist < 15][:2] or tracks[:1]
        self.routes = [self.route_through(e) for e in sorted(self.cross_edges)]
        self.frame, self.n_ticks, self.step_ms = None, 0, deque(maxlen=60)
        self.n_routes = self.n_added = self.n_trains = 0
        self.manual, self.gate, self.done = manual, threading.Semaphore(0), threading.Condition()  # --manual stepping

    # --- set-up ---
    def route_through(self, eid):
        """Edge ids of a drive along the crossing road that uses crossing edge eid: from the farthest edge of the same
        road upstream to the farthest downstream (within the net), shortest path between them."""
        e = self.net.getEdge(eid)
        (x0, y0), (x1, y1) = e.getShape()[0], e.getShape()[-1]
        d = (x1 - x0, y1 - y0)
        mid = lambda g: [sum(v) / 2 for v in zip(g.getShape()[0], g.getShape()[-1])]  # noqa: E731
        along = lambda g: (mid(g)[0] - x0) * d[0] + (mid(g)[1] - y0) * d[1]  # noqa: E731
        same = [g for g in self.net.getEdges() if g.getName() == e.getName() and g.allows("passenger")
                and ((g.getShape()[-1][0] - g.getShape()[0][0]) * d[0] + (g.getShape()[-1][1] - g.getShape()[0][1]) * d[1]) > 0]
        for up in sorted([g for g in same if along(g) < 0], key=along):
            for down in sorted([g for g in same if along(g) > 0], key=along, reverse=True):
                path, _ = self.net.getShortestPath(up, down, vClass="passenger")
                if path and e in path:
                    return [g.getID() for g in path]
        raise ValueError(f"no drive along {e.getName()} through {eid}")

    def arms(self):
        """Barrier arms for the scene: one per crossing edge, across its lanes just after the stop line, as lon/lat."""
        out = []
        for eid in sorted(self.cross_edges):
            e = self.net.getEdge(eid)
            pts = []
            for ln in (e.getLanes()[0], e.getLanes()[-1]):
                (x0, y0), (x1, y1) = ln.getShape()[0], ln.getShape()[1]
                n = math.hypot(x1 - x0, y1 - y0) or 1
                ux, uy = (x1 - x0) / n, (y1 - y0) / n
                for side in (-1, 1):
                    w = side * (ln.getWidth() / 2 + 0.8)          # the arm reaches a little past the lane
                    pts.append((x0 + 1.5 * ux - uy * w, y0 + 1.5 * uy + ux * w))
            a, b = max(((p, q) for p in pts for q in pts), key=lambda pq: math.dist(*pq))
            out.append([[round(v, 7) for v in self.net.convertXY2LonLat(*p)] for p in (a, b)])
        return out

    # --- SUMO ---
    def start(self):
        traci.start([sumolib.checkBinary("sumo"), "-n", str(self.net_path), "-r", str(self.demand),
                     "--seed", str(self.seed), "--time-to-teleport", "120", "--no-step-log", "true",
                     "--no-warnings", "true", "--step-length", f"{1 / self.hz:g}"])
        for k, r in enumerate(self.routes):
            traci.route.add(f"cross{k}", r)
        self.links = {t: [i for i, ls in enumerate(traci.trafficlight.getControlledLinks(t))
                          if any(out.rsplit("_", 1)[0] in self.cross_edges for _, out, _ in ls)] for t in self.tls}
        for t in self.tls:
            traci.trafficlight.setProgram(t, "off")
        self.base = {t: traci.trafficlight.getRedYellowGreenState(t) for t in self.tls}
        self.barrier, self.train = "up", None
        self.next_train = traci.simulation.getTime() + self.warmup_s + 40   # the first one soon after the warm-up
        traci.junction.subscribeContext(self.tls[0], tc.CMD_GET_VEHICLE_VARIABLE, RADIUS_M,
                                        [tc.VAR_POSITION, tc.VAR_ANGLE, tc.VAR_SPEED, tc.VAR_TYPE])
        while traci.simulation.getTime() < self.warmup_s:
            self._step()
        self.frame = self._frame()

    def close(self):
        traci.close()

    def _set_barrier(self, state):
        if state == self.barrier:
            return
        self.barrier = state
        for t in self.tls:
            if state == "up":
                traci.trafficlight.setProgram(t, "off")
            else:
                s = list(self.base[t])
                for i in self.links[t]:
                    s[i] = "y" if state == "warn" else "r"
                traci.trafficlight.setRedYellowGreenState(t, "".join(s))

    def _step(self):
        t = traci.simulation.getTime()
        p = self.c["flow_vps"] / self.hz                 # cars onto the crossing road, each way
        for k in range(len(self.routes)):
            if self.rng.random() < p:
                vtype = self.rng.choices([m for m, _ in MIX], [w for _, w in MIX])[0]
                traci.vehicle.add(f"x{self.n_added}", f"cross{k}", typeID=vtype, departLane="best", departSpeed="max")
                self.n_added += 1
        if self.train is None and t >= self.next_train:
            k = self.n_trains % len(self.tracks)
            self.train = Train(self.tracks[k], 1 if self.n_trains % 2 == 0 else -1, t, self.c)
            self.n_trains += 1
        if self.train is not None:
            tr = self.train
            if t >= tr.clear_t() + self.c["after_s"]:
                self._set_barrier("up")
            elif t >= tr.arrive_t() - self.c["warn_s"] + 3:
                self._set_barrier("down")
            elif t >= tr.arrive_t() - self.c["warn_s"]:
                self._set_barrier("warn")
            if tr.done(t) and self.barrier == "up":
                self.train = None
                self.next_train = t + self.rng.uniform(*self.c["train_every_s"])
        traci.simulationStep()

    def tick(self):
        if self.manual:
            self.gate.acquire()
        t0 = time.perf_counter()
        if traci.simulation.getTime() >= RESTART_S and self.barrier == "up" and self.train is None:
            traci.close()
            self.start()
        self._step()
        self.frame = self._frame()
        self.step_ms.append((time.perf_counter() - t0) * 1000)
        with self.done:
            self.n_ticks += 1
            self.done.notify_all()
        return self.frame

    def state(self):
        """For a recorder: sim time, barrier, and when the current or next train reaches the road."""
        tr = self.train
        return {"t": self.frame["t"] if self.frame else None, "barrier": self.barrier,
                "train_at": round(tr.arrive_t(), 1) if tr else round(self.next_train + self.c["approach_m"]
                                                                       / self.c["train_speed_ms"], 1),
                "train_clear": round(tr.clear_t(), 1) if tr else None}

    def step_n(self, n):
        """--manual: let n ticks run and wait for them."""
        with self.done:
            target = self.n_ticks + n
        for _ in range(n):
            self.gate.release()
        with self.done:
            self.done.wait_for(lambda: self.n_ticks >= target, timeout=60 + n)
        return self.state()

    def _frame(self):
        snap = traci.junction.getContextSubscriptionResults(self.tls[0]) or {}
        frame = build_frame(self.net, snap)
        t = traci.simulation.getTime()
        if self.train is not None and not self.train.done(t):
            frame["train"] = [[*(round(v, 7) for v in self.net.convertXY2LonLat(x, y)), round(h, 1)]
                              for x, y, h in self.train.cars(t)]
        frame["barrier"] = self.barrier != "up"
        return frame

    def scene(self):
        out = build_scene(self.net)
        lat, lon = self.c["latlon"]
        out["center"] = [lon, lat]
        out["label"] = "MOCK-UP · SIMULATION (SUMO)"
        out["rails"] = json.loads((ROOT / self.cfg["rail"]).read_text(encoding="utf-8"))
        out["crossing"] = {"arms": self.arms()}
        return out

    def post(self, obs):                                # the twin.server app's POST /observations: not used here
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config/site_9001_mock.yaml")
    ap.add_argument("--level", default="mid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hz", type=float, default=10.0, help="SUMO steps and frames a second")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--manual", action="store_true", help="advance only on POST /demo/step?n= (for twin.mock_video)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    twin = MockTwin(a.config, a.level, a.seed, a.hz, manual=a.manual)
    app = create_app(twin)

    @app.post("/demo/step")
    def step(n: int = 1):
        return twin.step_n(n)

    @app.get("/demo/state")
    def get_state():
        return twin.state()
    for _ in range(2):
        app.router.routes.insert(0, app.router.routes.pop())  # before the static mount at "/"
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
