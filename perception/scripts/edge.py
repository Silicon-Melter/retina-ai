"""Privacy edge of the live twin: each camera frame becomes an anonymous observation (perception/observe.py) POSTed to
the twin server; frames never leave this machine. A local-only panel (127.0.0.1) shows the newest annotated frame for
presenters.

    python scripts/edge.py --replay 2026-10-19 --from 17:20 [--to 17:35] --to-url http://127.0.0.1:8093/observations
                           [--cam 1654 --model dfine_x --thresh 0.3 --panel-port 8092]
    python scripts/edge.py --src rtsp://127.0.0.1:8554/cam1 --cam 9001 --to-url http://retina-hub:8093/observations
                           [--rate 5 | --rate 0] [--log /obs]
Replay reads packed frames from data/raw at 1 frame per wall second. --src reads a stream (or a video file) and takes
its newest frame --rate times a second (default 1; 0 = every new frame, as fast as detection allows; serve.Latest,
every frame decoded). Above 1 a second the observations are sent on a thread over one kept-open connection, newest
first: one that waits while the previous is still being sent is replaced, so a slow link never delays detection.
--log DIR appends every observation to DIR/obs_<cam>_<date>.jsonl on this machine (anonymous, like what is sent),
whatever the link does. lanes/<cam>.yaml decides the rest: with `reference` every frame is
registered to that view (1654); with `origin` it is a site file (planner cams.site_file) and positions come from its
own matrix, so the edge needs no other repo. GPU: D-FINE-X (RTX 3060 Ti, ~70 ms per 352x288 frame).
"""
import argparse
import datetime as dt
import http.client
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception import lanes  # noqa: E402
from perception.frames import read_frames  # noqa: E402
from perception.observe import Ground, SiteGround, observation  # noqa: E402
from perception.queue import frame_states  # noqa: E402
from perception.view import View  # noqa: E402

BGR = {"car": (80, 200, 60), "motorcycle": (0, 140, 255), "bus": (230, 120, 30), "truck": (200, 40, 200)}
PANEL_W = 1056  # the panel upscales small frames to about this width (352 px BMA frames x3)
PAGE = """<!doctype html><meta charset=utf-8><title>EDGE camera</title>
<body style="margin:0;background:#111;color:#eee;font:20px sans-serif;text-align:center">
<p id=c style="margin:12px">%s</p><img id=i style="max-width:100%%">
<script>
const c=document.getElementById('c'),i=document.getElementById('i');
async function tick(){try{const r=await fetch('/frame.jpg?t='+Date.now());
if(r.ok){i.src=URL.createObjectURL(await r.blob());c.textContent=r.headers.get('X-Caption')||c.textContent}}catch(e){}}
tick();setInterval(tick,1000);
</script>"""


class Panel:
    """The newest annotated frame, served on 127.0.0.1 only (the one place pixels go, and it is local)."""

    def __init__(self, port, label):
        self.jpg, self.label, self.caption = None, label, label
        panel = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/frame.jpg" and panel.jpg:
                    body, ctype = panel.jpg, "image/jpeg"
                elif path == "/":
                    body, ctype = (PAGE % panel.caption).encode(), "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Caption", panel.caption.encode("utf-8").decode("latin-1"))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), H)  # host hard-coded: never reachable from outside
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def update(self, img, cfg, off, dets, ts):
        k = max(1, round(PANEL_W / img.shape[1]))
        big = lanes.draw(img, cfg, k, off)
        for cls, _, x1, y1, x2, y2 in dets:
            cv2.rectangle(big, (round(x1 * k), round(y1 * k)), (round(x2 * k), round(y2 * k)), BGR[cls], 2)
        ok, buf = cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self.jpg = buf.tobytes()
            self.caption = f"{self.label} {ts[:19].replace('T', ' ')}"


def frames(args):
    """(ts, bgr) from the packed day (--replay, one frame per wall second) or the stream (--src, --rate a second;
    rate 0: every new frame)."""
    t0 = time.monotonic()
    if args.src:
        from serve import Latest  # scripts/serve.py: decoded on a thread, reconnecting
        stream, last = Latest(args.src, keyframes=False), 0
        while True:
            if args.rate:
                t0 = max(t0 + 1 / args.rate, time.monotonic() - 1)  # a slow detector does not pile up a backlog
                time.sleep(max(0.0, t0 - time.monotonic()))
            if stream.n != last:  # nothing is sent while the stream gives no new frame
                last = stream.n
                yield dt.datetime.now().astimezone().isoformat(timespec="milliseconds"), stream.frame
            elif not args.rate:
                time.sleep(0.004)
    for n, (ts, _, img) in enumerate(read_frames(args.cam, args.replay, args.t_from, args.t_to)):
        time.sleep(max(0.0, t0 + n - time.monotonic()))
        yield ts, img


def post(url, obs):
    """HTTP status of the POST, or None (one line printed) on any failure."""
    try:
        req = urllib.request.Request(url, json.dumps(obs).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1) as r:
            return r.status
    except Exception as e:  # never crash the edge
        print(f"{obs['ts']} post failed: {e}", flush=True)
        return None


class Sender:
    """Posts observations on a thread over one kept-open connection. Only the newest waiting one is kept: a slow
    link drops observations (counted) instead of delaying the detector."""

    def __init__(self, url):
        u = urllib.parse.urlsplit(url)
        self.host, self.path = u.netloc, u.path
        self.slot, self.status, self.sent, self.dropped = None, None, 0, 0
        self.cv = threading.Condition()
        threading.Thread(target=self.run, daemon=True).start()

    def put(self, obs):
        with self.cv:
            self.dropped += self.slot is not None
            self.slot = obs
            self.cv.notify()
        return self.status  # of the last observation that finished sending

    def run(self):
        conn = None
        while True:
            with self.cv:
                while self.slot is None:
                    self.cv.wait()
                obs, self.slot = self.slot, None
            try:
                conn = conn or http.client.HTTPConnection(self.host, timeout=1)
                conn.request("POST", self.path, json.dumps(obs).encode(), {"Content-Type": "application/json"})
                r = conn.getresponse()
                r.read()
                self.status, self.sent = r.status, self.sent + 1
            except Exception as e:  # never crash the edge; the next one opens a new connection
                if self.status is not None:
                    print(f"{obs['ts']} post failed: {e}", flush=True)
                self.status = None
                if conn:
                    conn.close()
                conn = None
                time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--replay", metavar="DAY", help="packed day of the camera, e.g. 2026-10-19")
    src.add_argument("--src", help="live stream (rtsp://...) or a video file")
    ap.add_argument("--cam", default="1654", help="lane or site file lanes/<cam>.yaml")
    ap.add_argument("--from", dest="t_from", default="00:00")
    ap.add_argument("--to", dest="t_to", default="24:00")
    ap.add_argument("--to-url", required=True, help="twin server endpoint the observations are POSTed to")
    ap.add_argument("--model", default="dfine_x")  # dfine_x_vd (VisDrone fine-tune) is not published
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--panel-port", type=int, default=8092)
    ap.add_argument("--rate", type=float, default=1.0, help="--src: observations a second (0: every new frame)")
    ap.add_argument("--log", type=Path, help="directory on this machine for every observation, as JSON lines")
    args = ap.parse_args()

    from perception.detect import Detector
    cfg = lanes.load(args.cam)
    view = View.from_cfg(cfg) if "reference" in cfg else None  # no reference: the camera is taken as fixed
    ground = SiteGround(cfg) if "origin" in cfg else Ground(args.cam, view)
    det = Detector(args.model)
    what = f"REPLAY {args.replay} {args.t_from}-{args.t_to}" if args.replay else f"LIVE {args.src}"
    panel = Panel(args.panel_port, f"EDGE · camera {args.cam} · {'REPLAY' if args.replay else 'LIVE'}")
    print(f"edge: {args.model} on {args.cam} {what} -> {args.to_url}; panel http://127.0.0.1:{args.panel_port}/",
          flush=True)

    fast = bool(args.src) and args.rate != 1.0  # more (or fewer) than one a second: sent on a thread, one line a second
    sender = Sender(args.to_url) if fast else None
    if args.log:
        args.log.mkdir(parents=True, exist_ok=True)
    ms, n, said, n_said = [], 0, time.monotonic(), 0
    for ts, img in frames(args):
        off = view.offset(img) if view else (0.0, 0.0)
        dets, states = [], []
        if off is not None:
            t0 = time.perf_counter()
            dets = det([img], thresh=args.thresh)[0]
            ms.append((time.perf_counter() - t0) * 1000)
            states = frame_states(dets, cfg, off, ts)
        obs = observation(args.cam, ts, off, dets, states, ground, cfg)
        if args.log:
            with open(args.log / f"obs_{args.cam}_{ts[:10].replace('-', '')}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(obs, separators=(",", ":")) + "\n")
        status = sender.put(obs) if fast else post(args.to_url, obs)
        n += 1
        if fast and time.monotonic() - said < 1:
            continue  # the panel and the log line once a second
        if off is not None:
            panel.update(img, cfg, off, dets, ts)
        line = (f"{ts} view_ok={obs['view_ok']} objects={len(obs['objects'])} dets={len(dets)} "
                f"detect={ms[-1] if off is not None else 0:.0f} ms post={status}")
        if fast:
            line += f" rate={(n - n_said) / (time.monotonic() - said):.1f}/s sent={sender.sent} dropped={sender.dropped}"
            said, n_said = time.monotonic(), n
        print(line, flush=True)
    print(f"{n} frames, mean detect {sum(ms) / max(len(ms), 1):.1f} ms", flush=True)


if __name__ == "__main__":
    main()
