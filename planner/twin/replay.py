"""Replay of a reconstructed site recording (twin.reconstruct) in the twin viewer, for watching or recording.

    python -m twin.replay --frames data/site_9001/reconstruct/tracks_20261207.jsonl [--config config/site_9001.yaml]
        [--port 8099] [--manual]

Serves the frames of the file in order at --hz (the file's rate), with the site's scene: roads, railway and the camera's
footprint, the wall-clock time of each frame on the clock chip and a banner saying what the vehicles are. --manual:
a frame advances only on POST /demo/step?n=N (twin.replay_video), GET /demo/state gives t and the frames left. The
last frame is held at the end. No SUMO; positions only, no camera pixels.
"""
import argparse
import json
import logging
import threading
import time
from collections import Counter, deque
from datetime import datetime, timezone, timedelta
from pathlib import Path

import sumolib

from cams import geo
from planner.netcfg import ROOT, load
from twin.server import HOST, build_scene, create_app

BKK = timezone(timedelta(hours=7))
BANNER = ("RECONSTRUCTED FROM THE CAMERA, 7 DEC 2026 — the camera's anonymous detections, linked into continuous "
          "paths offline; the 3D models are stand-ins")


class ReplayTwin:
    def __init__(self, cfg_path, frames_path, hz=10.0, manual=False):
        cfg, net_path, _, data = load(cfg_path)
        self.cfg, self.data, self.hz = cfg, data, hz
        self.net = sumolib.net.readNet(str(net_path))
        self.frames = [json.loads(line) for line in open(frames_path)]
        self.i, self.frame, self.n_ticks, self.step_ms = -1, None, 0, deque(maxlen=60)
        self.manual, self.gate, self.done = manual, threading.Semaphore(0), threading.Condition()

    def start(self):
        self._advance()

    def close(self):
        pass

    def _advance(self):
        self.i = min(self.i + 1, len(self.frames) - 1)
        f = self.frames[self.i]
        counts = Counter(v[1] for v in f["vehicles"])
        self.frame = {"t": f["t"], "wall": datetime.fromtimestamp(f["t"], BKK).isoformat(timespec="seconds"),
                      "vehicles": f["vehicles"], "tls": [],
                      "camera": {"view_ok": True, "age_s": 0.0, "lanes": [],
                                 "objects": {k: counts.get(k, 0) for k in ("car", "motorcycle", "bus", "truck")}}}

    def tick(self):
        if self.manual:
            self.gate.acquire()
        t0 = time.perf_counter()
        self._advance()
        self.step_ms.append((time.perf_counter() - t0) * 1000)
        with self.done:
            self.n_ticks += 1
            self.done.notify_all()
        return self.frame

    def state(self):
        return {"t": self.frame["t"] if self.frame else None, "left": len(self.frames) - 1 - self.i}

    def step_n(self, n):
        with self.done:
            target = self.n_ticks + n
        for _ in range(n):
            self.gate.release()
        with self.done:
            self.done.wait_for(lambda: self.n_ticks >= target, timeout=60 + n)
        return self.state()

    def scene(self):
        lat, lon = self.cfg["camera_latlon"]
        cam = str(self.cfg["camera"])
        calib = geo.load(cam)
        ring = geo.footprint(geo.homography(calib), calib["origin"], calib["frame"], calib.get("far_m", geo.FAR_M),
                             calib.get("k1"))
        camera = {"cam": cam, "lon": lon, "lat": lat, "lanes": [],
                  "footprint": [[round(x, 6), round(y, 6)] for y, x in ring]}
        out = build_scene(self.net, camera)
        out.update(observed_only=True, label="RECONSTRUCTED FROM THE CAMERA", banner=BANNER)
        if self.cfg.get("rail"):
            out["rails"] = json.loads((ROOT / self.cfg["rail"]).read_text(encoding="utf-8"))
        return out

    def post(self, obs):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config/site_9001.yaml")
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--manual", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    twin = ReplayTwin(a.config, a.frames, a.hz, a.manual)
    app = create_app(twin)

    @app.post("/demo/step")
    def step(n: int = 1):
        return twin.step_n(n)

    @app.get("/demo/state")
    def get_state():
        return twin.state()
    for _ in range(2):
        app.router.routes.insert(0, app.router.routes.pop())  # before the static mount at "/"
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
