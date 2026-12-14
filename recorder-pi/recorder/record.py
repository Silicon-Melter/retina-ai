"""Record JPEG snapshots from one HTTP(S) URL to local disk, about one frame per second.

Each interval the URL is fetched; the body is kept only if it starts with the JPEG
magic bytes. A frame whose decoded grayscale pixels equal the previous frame is
skipped: a stalled source often re-sends the last frame re-encoded (new bytes, same
pixels), so bytes alone are not enough to dedupe.

Output: <out>/<cam>/<YYYY-MM-DD>/<HHMMSS_mmm>.jpg plus index.csv (ts,file,bytes,md5)
per day, timestamps in Asia/Bangkok local time.

    python recorder/record.py --cam lobby --url http://host/snapshot.jpg --out /srv/retina/raw

The URL may also come from the SNAPSHOT_URL environment variable (keeps credentials
out of the process list).
"""
import argparse
import csv
import datetime as dt
import hashlib
import os
import re
import shutil
import time
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import requests

BKK = ZoneInfo("Asia/Bangkok")
MIN_FREE = 30e9  # bytes; below this, stop saving so the disk never fills
MISS_LIMIT = 5  # consecutive misses before backing off
BACKOFF_S = 30


def cam_name(value):
    """argparse type: the camera name becomes a folder name, so allow only safe characters."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise argparse.ArgumentTypeError("--cam may contain only letters, digits, '_' and '-'")
    return value


def redact(text, url):
    """Remove the URL's user:password@ part from text, so credentials never reach the log."""
    parts = urlsplit(url)
    if parts.username is not None or parts.password is not None:
        userinfo = url.split("//", 1)[-1].split("@", 1)[0]
        text = text.replace(userinfo + "@", "")
        for secret in (parts.username, parts.password):
            if secret:
                text = text.replace(secret, "***")
    return text


def fetch(s, url):
    """JPEG bytes from the URL, or None if the body is not a JPEG."""
    r = s.get(url, timeout=10)
    r.raise_for_status()
    return r.content if r.content[:2] == b"\xff\xd8" else None


def save(out, cam, jpg, md5):
    now = dt.datetime.now(BKK)
    day = out / cam / now.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    name = now.strftime("%H%M%S_") + f"{now.microsecond // 1000:03d}.jpg"
    (day / name).write_bytes(jpg)
    index = day / "index.csv"
    new = not index.exists()
    with index.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts", "file", "bytes", "md5"])
        w.writerow([now.isoformat(timespec="milliseconds"), name, len(jpg), md5])


def step(s, url, out, cam, state):
    """One poll. state holds last (previous pixels), misses, saved, skipped. True means back off now."""
    try:
        jpg = fetch(s, url)
    except requests.RequestException as e:
        print(f"{dt.datetime.now(BKK):%H:%M:%S} error: {redact(str(e), url)}", flush=True)
        jpg = None
    if jpg is None:
        state["misses"] += 1
        if state["misses"] >= MISS_LIMIT:
            state["misses"] = 0
            return True
        return False
    state["misses"] = 0
    px = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
    last = state["last"]
    # px is None for a truncated JPEG: skip it
    if px is not None and (last is None or px.shape != last.shape or not np.array_equal(px, last)):
        if shutil.disk_usage(out).free < MIN_FREE:
            state["skipped"] += 1
        else:
            save(out, cam, jpg, hashlib.md5(jpg).hexdigest())
            state["saved"] += 1
        state["last"] = px
    return False


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Record JPEG snapshots from one URL.")
    ap.add_argument("--cam", type=cam_name, required=True, help="camera name (used as a folder name)")
    ap.add_argument("--url", default=os.environ.get("SNAPSHOT_URL"), help="snapshot URL (default: $SNAPSHOT_URL)")
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between polls")
    args = ap.parse_args(argv)
    if not args.url:
        ap.error("give --url or set SNAPSHOT_URL")
    return args


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    state = dict(last=None, misses=0, saved=0, skipped=0)
    t_report = time.time()
    while True:
        t0 = time.time()
        if step(s, args.url, args.out, args.cam, state):  # source down: back off, then open a fresh session
            s = requests.Session()
            time.sleep(BACKOFF_S)
        if time.time() - t_report >= 60:
            low = f", skipped {state['skipped']}: disk below {MIN_FREE / 1e9:.0f} GB free" if state["skipped"] else ""
            print(f"{dt.datetime.now(BKK):%H:%M:%S} saved {state['saved']} frames in last minute{low}", flush=True)
            state["saved"] = state["skipped"] = 0
            t_report = time.time()
        time.sleep(max(0.0, args.interval - (time.time() - t0)))


if __name__ == "__main__":
    main()
