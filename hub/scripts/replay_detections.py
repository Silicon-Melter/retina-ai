#!/usr/bin/env python3
"""Replays recorded detections into the hub, one tick a second: the demo feed of the traffic map (H3c).

    export HUB_INGEST_URL=http://<hub tailnet IP>:8001 RETINA_INGEST_TOKEN=<token>
    python scripts/replay_detections.py [--cams 1768] [--minutes 5] [--dry-run]

This stands in for perception's live `detections`. It reads planner's
data/det/2026-10-19_0900/<id>.parquet (read only; a 30-minute recording; columns ts, sec, cls, score, x1, y1, x2, y2).
For recording second k, each camera sends the first frame whose `sec` is at least k: boxes with score >= 0.3, the
coordinates rounded to 1 decimal and the score to 3. One POST per tick to $HUB_INGEST_URL/api/ingest carries one
`detections` record per camera, flagged "feed": "replay" (so the traffic map says "source": "replay") and with the
frame's own time in "recorded_at". A camera with no frame for a second (the recording is over) sends an empty box
list: it stays online, with no vehicles. The cameras are the ones exported to hub/cams/ unless --cams names others;
the hub ignores a camera it has no export for. Frames with no detection at all are missing from the files, so for
those seconds the next frame with boxes is sent.

Ticks are paced on time.monotonic, so N ticks take about N seconds; a slow POST is made up for, not added. A failed
POST prints its status and a short reason and the replay carries on; ten in a row stop it. The token is read from the
environment, goes only into the Authorization header (which a redirect does not carry) and is never printed. pandas
and pyarrow are needed only to read the parquet files, so the hub's .venv can import this module (the tests do).
--dry-run prints the number of ticks and the first record, and posts nothing.
"""
import argparse
import bisect
import json
import math
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.client import HTTPException
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAMS_DIR = ROOT / "hub" / "cams"
DET_DIR = ROOT.parent / "planner" / "data" / "det" / "2026-10-19_0900"
COLUMNS = ("ts", "sec", "cls", "score", "x1", "y1", "x2", "y2")  # of the parquet files, in this order
FRAME_SIZE = (352, 288)
MIN_SCORE = 0.3  # the hub's own threshold (trafficmap.MIN_SCORE): nothing lower is worth sending
MAX_FAILURES = 10  # POSTs failed in a row that stop the replay
BKK = timezone(timedelta(hours=7))


def default_cams():
    return sorted(p.stem for p in CAMS_DIR.glob("*.json"))


def load_rows(path):
    """The rows of one camera's parquet as tuples in COLUMNS order. pandas is imported here, not at the top, so that
    the module imports without it."""
    import pandas as pd

    return pd.read_parquet(path, columns=list(COLUMNS)).itertuples(index=False, name=None)


def frames_by_second(rows):
    """{k: (ts, boxes)} for every whole recording second k from 0 to the last frame: the first frame whose `sec` is at
    least k. A row is a tuple in COLUMNS order or a dict; the rows that share a `ts` are one frame. Boxes under
    MIN_SCORE are dropped (a frame left with none is still a frame), coordinates rounded to 1 decimal, the score to 3."""
    frames = {}  # ts -> [sec, boxes]
    for r in rows:
        if not isinstance(r, dict):
            r = dict(zip(COLUMNS, r))
        frame = frames.setdefault(r["ts"], [float(r["sec"]), []])
        if r["score"] >= MIN_SCORE:
            coordinates = [round(float(r[c]), 1) for c in ("x1", "y1", "x2", "y2")]
            frame[1].append(coordinates + [r["cls"], round(float(r["score"]), 3)])
    ordered = sorted((sec, ts, boxes) for ts, (sec, boxes) in frames.items())
    seconds = [sec for sec, _, _ in ordered]
    by_second = {}
    for k in range(math.floor(seconds[-1]) + 1 if seconds else 0):
        _, ts, boxes = ordered[bisect.bisect_left(seconds, k)]
        by_second[k] = (ts, boxes)
    return by_second


def make_ticks(frames, first, count):
    """`count` ticks, one per recording second from `first`. `frames` is {camera: frames_by_second(...)}. A tick lists
    (camera, recorded_at, boxes) for every camera; one with no frame for that second gets (camera, None, [])."""
    return [[(cam, *by_second.get(k, (None, []))) for cam, by_second in frames.items()]
            for k in range(first, first + count)]


def make_records(tick, now):
    """The `detections` records of one tick, stamped with the datetime `now` (the hub reads no other time from them)."""
    stamp = now.astimezone(BKK).isoformat(timespec="milliseconds")
    records = []
    for cam, recorded_at, boxes in tick:
        record = {"timestamp": stamp, "source": cam, "event": "detections", "frame_size": list(FRAME_SIZE),
                  "boxes": boxes, "feed": "replay"}
        if recorded_at is not None:
            record["recorded_at"] = recorded_at
        records.append(record)
    return records


def phrase(status):
    """The standard reason phrase of an HTTP status: only our own words are printed, never the server's."""
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "unexpected status"


def run(ticks, post, sleep=time.sleep, clock=time.monotonic, wall=None):
    """Posts tick i at start + i seconds on `clock` (a late one at once). post(records) returns the HTTP status and may
    raise OSError or HTTPException; wall() gives the datetime for the records (default: now). A POST that does not
    answer 200 prints one line and the replay carries on. Returns (ticks sent, stopped), where stopped means
    MAX_FAILURES POSTs failed in a row."""
    wall = wall or (lambda: datetime.now(BKK))
    start, sent, failures = clock(), 0, 0
    for i, tick in enumerate(ticks):
        wait = start + i - clock()
        if wait > 0:
            sleep(wait)
        try:
            status = post(make_records(tick, wall()))
            problem = None if status == 200 else f"{status} {phrase(status)}"
        except (OSError, HTTPException) as e:
            problem = type(e).__name__  # never the message: it is not ours to print
        if problem is None:
            sent, failures = sent + 1, 0
            continue
        failures += 1
        print(f"tick {i}: POST failed: {problem}", flush=True)
        if failures == MAX_FAILURES:
            print(f"stopping: {MAX_FAILURES} POSTs failed in a row", flush=True)
            return sent, True
    return sent, False


def make_post(url, token, opener=None, timeout=5.0):
    """post(records): POSTs the records as JSON to {url}/api/ingest and returns the HTTP status (a connection that
    fails raises OSError). The token goes only into the Authorization header, set as an unredirected one so that a
    redirect cannot carry it to another host. The default opener ignores proxy settings: the hub is on the tailnet."""
    opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
    endpoint = url.rstrip("/") + "/api/ingest"

    def post(records):
        request = urllib.request.Request(endpoint, data=json.dumps(records).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with opener.open(request, timeout=timeout) as response:
                return response.status
        except urllib.error.HTTPError as e:
            e.close()
            return e.code

    return post


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cams", nargs="+", metavar="ID", help="camera ids (default: every hub/cams/<id>.json)")
    parser.add_argument("--det-dir", type=Path, default=DET_DIR, help="folder with <id>.parquet (default: %(default)s)")
    parser.add_argument("--minutes", type=float, default=5, help="how long to replay (default: %(default)s)")
    parser.add_argument("--start-s", type=int, default=0, help="seconds into the recording to start at (default: 0)")
    parser.add_argument("--dry-run", action="store_true", help="print the number of ticks and the first record; no POST")
    args = parser.parse_args(argv)
    url, token = os.environ.get("HUB_INGEST_URL"), os.environ.get("RETINA_INGEST_TOKEN")
    if not args.dry_run and not (url and token):
        raise SystemExit("set HUB_INGEST_URL (http://<hub tailnet IP>:8001) and RETINA_INGEST_TOKEN")
    cams = args.cams or default_cams()
    missing = [cam for cam in cams if not (args.det_dir / f"{cam}.parquet").is_file()]
    if missing:
        raise SystemExit(f"no {', '.join(cam + '.parquet' for cam in missing)} in {args.det_dir}")
    for cam in cams:
        if cam not in default_cams():
            print(f"warning: no hub/cams/{cam}.json, so the traffic map ignores camera {cam}", flush=True)
    frames = {cam: frames_by_second(load_rows(args.det_dir / f"{cam}.parquet")) for cam in cams}
    ticks = make_ticks(frames, args.start_s, round(args.minutes * 60))
    if not ticks:
        raise SystemExit("nothing to replay: --minutes gives no whole second")
    window = range(args.start_s, args.start_s + len(ticks))
    cameras = ", ".join(f"{cam} ({sum(k in by_second for k in window)} with a frame)"
                        for cam, by_second in frames.items())
    print(f"{len(ticks)} ticks from second {args.start_s} of the recording; cameras: {cameras}", flush=True)
    if args.dry_run:
        print(json.dumps(make_records(ticks[0], datetime.now(BKK))[0]), flush=True)
        return
    try:
        sent, stopped = run(ticks, make_post(url, token))
    except KeyboardInterrupt:
        raise SystemExit("stopped")
    print(f"{sent} of {len(ticks)} ticks sent", flush=True)
    if stopped:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
