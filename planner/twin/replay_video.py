"""Video of a reconstructed site recording (twin.replay --manual), smooth: one frame of the file per video step.

    python -m twin.replay --frames <file> --manual --port 8099 &
    python -m twin.replay_video --base http://127.0.0.1:8099/ --out data/site_9001/reconstruct/video --seconds 1980

Real time at 10 frames a second of the file and 24 video frames a second (twin.record's Stage places the vehicles
between file frames). The camera is the original twin recording's (twin.live_record on 2026-12-07) unless --cam is
given as JSON. No captions. Writes <out>/replay/*.png and <out>/replay.mp4 (H.264).
"""
import argparse
import json
import subprocess
from pathlib import Path

from twin.record import Stage

VIEW = {"lon": 100.77805, "lat": 13.72834, "zoom": 18.6, "pitch": 50, "bearing": -124}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:8099/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--hz", type=float, default=10.0, help="frames a second in the file")
    ap.add_argument("--cam", type=json.loads, default=VIEW)
    a = ap.parse_args()
    s = Stage(a.base, a.out, fps=24, params="&" + "&".join(f"{k}={v}" for k, v in a.cam.items()))
    try:
        s.js(f"__twin.cam({json.dumps(a.cam)}); return 1")
        s.shot("replay", a.seconds, speed=a.hz)
    finally:
        s.close()
    out = a.out / "replay.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", str(a.out / "replay" / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)],
                   check=True)
    print(out)


if __name__ == "__main__":
    main()
