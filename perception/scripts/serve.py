"""Live perception service: one camera stream in, a lane_state record per interval out to the RETINA hub.

    python scripts/serve.py --src rtsp://127.0.0.1:8554/live --cam 1654     (defaults: --model dfine_x, --thresh 0.3)
Decodes only the stream's keyframes (PyAV, one per second from the camera) on a background thread and keeps the newest.
Every --interval it runs the detector and the queue logic (lanes/<cam>.yaml) and POSTs to the hub's ingest:
    {"timestamp", "source", "event": "lane_state", "frame_size", "model", "latency_ms", "lanes": [LaneState, ...]}
While the hub's MediaMTX serves its offline placeholder (path "online" false at --api) no record is posted.
Hub address and token come from the hub's .env (RETINA_INGEST_HOST, RETINA_INGEST_PORT, RETINA_INGEST_TOKEN).
The stream must show the lane file's view at its frame size; view registration (perception/view.py) isn't applied.
"""
import argparse
import datetime as dt
import os
import sys
import threading
import time
from pathlib import Path

import av
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.detect import MODELS, Detector  # noqa: E402
from perception.lanes import load  # noqa: E402
from perception.queue import frame_states  # noqa: E402


class Latest:
    """Decodes only the keyframes of src on a thread (reconnecting after errors) and keeps the newest as BGR.
    keyframes=False decodes every frame (scripts/edge.py: the field camera sends a keyframe only every 2 s)."""

    def __init__(self, src, keyframes=True):
        self.src, self.keyframes, self.frame, self.n = src, keyframes, None, 0
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        live = self.src.startswith("rtsp://")
        opts = {"rtsp_transport": "tcp", "fflags": "nobuffer", "flags": "low_delay"} if live else None
        while True:
            try:
                with av.open(self.src, options=opts, timeout=(10, 10) if live else None) as c:
                    stream = c.streams.video[0]
                    if self.keyframes:
                        stream.codec_context.skip_frame = "NONKEY"
                    t0 = time.monotonic()
                    for f in c.decode(stream):
                        if not live:  # a file is read at video speed, like a stream
                            time.sleep(max(0.0, t0 + float(f.time) - time.monotonic()))
                        self.frame, self.n = f.to_ndarray(format="bgr24"), self.n + 1
                why = "ended"
            except Exception as e:
                why = f"failed: {e}"
            print(f"stream {self.src} {why}, retrying in 3 s", flush=True)
            time.sleep(3)


def source_online(api, path):
    """True if the real source feeds the path, False if MediaMTX serves its always-available placeholder, None if unknown."""
    try:
        r = requests.get(f"{api}/v3/paths/get/{path}", timeout=1)
        r.raise_for_status()
        online = r.json().get("online")
    except (requests.RequestException, ValueError) as e:
        return None, f"MediaMTX API {api} unusable ({e}), not skipping"
    return online, None if online is not None else f"MediaMTX path {path} has no 'online' field, not skipping"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="stream URL (rtsp://...) or video file")
    ap.add_argument("--cam", required=True, help="camera id, e.g. 1654: reads lanes/<cam>.yaml")
    ap.add_argument("--source", default="cam1", help="hub source name")
    # public COCO weights; the VisDrone fine-tune (dfine_x_vd) was the live model but its weights are not published
    ap.add_argument("--model", choices=MODELS, default="dfine_x")
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between lane_state records")
    ap.add_argument("--api", default="http://127.0.0.1:9997", help="MediaMTX API, to skip the offline placeholder; '' disables")
    ap.add_argument("--path", default="live", help="MediaMTX path of --src")
    args = ap.parse_args()

    cfg = load(args.cam)
    url = f"http://{os.environ['RETINA_INGEST_HOST']}:{os.environ.get('RETINA_INGEST_PORT', '8001')}/api/ingest"
    auth = {"Authorization": f"Bearer {os.environ['RETINA_INGEST_TOKEN']}"}
    det = Detector(args.model)
    stream = Latest(args.src)
    print(f"{args.model} on {args.src} -> {url} as {args.source}, every {args.interval} s", flush=True)

    last_n, lat, nxt = 0, [], time.monotonic()
    min_t, min_n, online, note = time.monotonic(), 0, True, None
    while True:
        nxt += args.interval
        time.sleep(max(0.0, nxt - time.monotonic()))
        if time.monotonic() - min_t >= 60:
            print(f"decoded {(stream.n - min_n) * 60 / (time.monotonic() - min_t):.1f} keyframes/min", flush=True)
            min_t, min_n = time.monotonic(), stream.n
        if args.api:
            up, msg = source_online(args.api, args.path)
            if msg != note:
                note = msg
                if msg:
                    print(msg, flush=True)
            if up != online and up is not None:
                print(f"camera {'online' if up else 'offline (MediaMTX placeholder), skipping records'}", flush=True)
            if up is not None:
                online = up
            if up is False:
                continue
        if stream.n == last_n:  # no new keyframe since the last record
            continue
        frame, last_n = stream.frame, stream.n
        ts = dt.datetime.now().astimezone().isoformat(timespec="milliseconds")
        t0 = time.perf_counter()
        dets = det([frame], thresh=args.thresh)[0]
        lanes = frame_states(dets, cfg, (0, 0), ts)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        rec = {"timestamp": ts, "source": args.source, "event": "lane_state", "frame_size": [frame.shape[1], frame.shape[0]],
               "model": args.model, "latency_ms": ms, "lanes": [s.model_dump() for s in lanes]}
        try:
            requests.post(url, json=rec, headers=auth, timeout=2).raise_for_status()
        except requests.RequestException as e:
            print(f"{ts} hub post failed: {e}", flush=True)
        lat.append(ms)
        if len(lat) >= 60:
            print(f"{ts} {len(lat)} records, detect+queue mean {sum(lat) / len(lat):.0f} ms, max {max(lat):.0f} ms", flush=True)
            lat = []


if __name__ == "__main__":
    main()
