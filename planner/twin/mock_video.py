"""Video of the KMITL mock-up twin (twin.mock): a fly-in, the level crossing as a train passes, a wide view.

    python -m twin.mock --manual --port 8099 &
    python -m twin.mock_video --base http://127.0.0.1:8099/ --out data/site_9001/mock_video

Drives the manual twin frame by frame with twin.record's Stage (headless Firefox), so the driving is smooth however slow
the rendering is: one sim step (0.1 s) per frame advance, `speed` steps per video second (10 = real time). Writes
<out>/<shot>/*.png and <out>/kmitl_mock_twin.mp4 (H.264). Simulation only: no camera pixels.
"""
import argparse
import subprocess
from pathlib import Path

from twin.record import Stage, fly

CROSS = {"lon": 100.778074, "lat": 13.728396}
REAL = 10  # steps per video second at real time (twin.mock --hz 10)


def orbit(b0, b1, zoom, pitch):
    """Camera turning around the crossing from bearing b0 to b1."""
    return lambda u, stage: {**CROSS, "zoom": zoom, "pitch": pitch, "bearing": b0 + (b1 - b0) * u}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:8099/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--speed", type=float, default=2.0, help="times real time during the train (1 = real time)")
    a = ap.parse_args()
    s = Stage(a.base, a.out, fps=24)
    try:
        st = s.step(1)
        wide = {**CROSS, "zoom": 16.9, "pitch": 40, "bearing": -60}
        near = {**CROSS, "zoom": 18.9, "pitch": 58, "bearing": -95}
        s.caption("KMITL level crossing, Chalong Krung Rd · mock-up twin: simulated traffic (SUMO), made-up volumes")
        s.shot("01_flyin", 8, cam=fly(wide, near), speed=REAL)
        start = st["train_at"] - 25 - 6                # 6 s before the barriers start to close
        while st["t"] < start:                          # not filmed
            st = s.post(f"demo/step?n={max(1, min(50, round((start - st['t']) * REAL)))}")
        s.step(1)
        s.caption(f"A train approaches: the barriers close 25 s before it reaches the road ({a.speed:g}× speed)")
        clear = st["train_clear"] + 6 + 14              # barriers up, then the queue drains
        secs = (clear - st["t"]) / a.speed
        s.shot("02_crossing", secs, cam=orbit(-95, -140, 19.2, 60), speed=REAL * a.speed)
        s.caption("Queues build at the closed crossing and clear when the barriers lift")
        s.shot("03_wide", 8, cam=fly({**CROSS, "zoom": 19.2, "pitch": 60, "bearing": -140},
                                     {**CROSS, "zoom": 17.4, "pitch": 45, "bearing": -170}), speed=REAL)
    finally:
        s.close()
    parts = []
    for shot in ("01_flyin", "02_crossing", "03_wide"):
        mp4 = a.out / f"{shot}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", str(a.out / shot / "%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4)], check=True)
        parts.append(mp4)
    (a.out / "list.txt").write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    out = a.out / "kmitl_mock_twin.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(a.out / "list.txt"),
                    "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    print(out)


if __name__ == "__main__":
    main()
