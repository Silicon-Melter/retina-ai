"""Write an MP4 from the packed frames of one camera-day, for testing a live stream pipeline.

    python scripts/frames_to_mp4.py --cam 1654 --day 2026-10-19 --from 17:00 --to 17:02 --out /tmp/test.mp4
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.frames import read_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", required=True)
    ap.add_argument("--day", required=True)
    ap.add_argument("--from", dest="t_from", default="00:00")
    ap.add_argument("--to", dest="t_to", default="24:00")
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    n = 0
    for ts, f, bgr in read_frames(args.cam, args.day, args.t_from, args.t_to, args.root):
        if writer is None:
            h, w = bgr.shape[:2]
            writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
        writer.write(bgr)
        n += 1
    if n == 0:
        print("no frames")
        sys.exit(1)
    writer.release()
    print(f"{n} frames {w}x{h} at {args.fps} fps -> {args.out}")


if __name__ == "__main__":
    main()
