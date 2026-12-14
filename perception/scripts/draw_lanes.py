"""Draw lanes/<cam>.yaml (lane outlines, ids, stop lines, masks) on a day and a night frame, for a person to check.

    python scripts/draw_lanes.py --cam 1654 --day 2026-10-19 --out data/lanes
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.frames import read_frames  # noqa: E402
from perception.lanes import draw, load  # noqa: E402
from perception.view import View  # noqa: E402

SCALE = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="1654")
    ap.add_argument("--day", default="2026-10-19")
    ap.add_argument("--times", nargs="+", default=["08:54", "17:30", "03:00"], help="one frame from each HH:MM")
    ap.add_argument("--out", type=Path, default=Path("data/lanes"))
    args = ap.parse_args()

    cfg = load(args.cam)
    view = View.from_cfg(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    for t in args.times:
        ts, _, img = next(read_frames(args.cam, args.day, t))
        off = view.offset(img)
        if off is None:
            print(f"{ts}: not the lane file's view, skipped")
            continue
        out = draw(img, cfg, SCALE, off)
        for u1, v1, u2, v2 in cfg["masks"]:
            cv2.rectangle(out, (int((u1 + off[0]) * SCALE), int((v1 + off[1]) * SCALE)),
                          (int((u2 + off[0]) * SCALE), int((v2 + off[1]) * SCALE)), (255, 0, 255), 1)
        p = args.out / f"{args.cam}_{args.day}_{t.replace(':', '')}.png"
        cv2.imwrite(str(p), out)
        print(f"{ts} offset ({off[0]:.1f}, {off[1]:.1f}) -> {p}")


if __name__ == "__main__":
    main()
