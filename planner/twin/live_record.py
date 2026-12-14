"""Record the live twin viewer as video, headless: one screenshot per 1/FPS s of wall time, in 10-minute segments.

    python -m twin.live_record --url "http://127.0.0.1:8093/?lon=100.77805&lat=13.72834&zoom=18.6&pitch=50&bearing=-124"
        --out data/site_9001/recordings [--fps 2]

Files: <out>/twin_YYYYMMDD_HHMMSS.mkv, played back in real time. The name is when ffmpeg opened the segment, up to
about 30 s after its first frame (the encoder buffers), so line the video up with the camera's by the clocks on
screen: the viewer's clock chip shows the wall time of each frame. Measured 2026-12-07: the two clocks agree within
1 s over a 40 s side-by-side clip. A slow screenshot repeats the last frame, so the video never drifts from the wall clock; a browser
or server failure starts a new browser after 5 s. The frames are of the twin only (no camera pixels). Stop with
SIGTERM: the open segment is closed. Uses twin.record's geckodriver on port 4444, so one recorder at a time.
"""
import argparse
import base64
import signal
import subprocess
import time
from pathlib import Path

from twin.record import Browser, call

SEGMENT_S = 600


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(a.fps), "-c:v", "png", "-i", "-",
         "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-pix_fmt", "yuv420p", "-g", str(int(10 * a.fps)), "-f", "segment", "-segment_time", str(SEGMENT_S),
         "-reset_timestamps", "1", "-strftime", "1", str(a.out / "twin_%Y%m%d_%H%M%S.mkv")], stdin=subprocess.PIPE)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    t0, n, png, slow = time.monotonic(), 0, None, 0
    try:
        while not stop:
            b = None
            try:
                b = Browser()
                b.go(a.url)
                time.sleep(8)  # scene, buildings and the first frames
                while not stop:
                    t = time.monotonic()
                    png = base64.b64decode(call("GET", f"/session/{b.sid}/screenshot"))
                    slow += time.monotonic() - t > 1 / a.fps
                    due = int((time.monotonic() - t0) * a.fps) + 1  # frames the video must hold by now
                    for _ in range(max(1, due - n)):
                        ff.stdin.write(png)
                    n = max(n + 1, due)
                    if n % int(60 * a.fps) == 0:
                        print(f"{time.strftime('%T')} {n} frames, {slow} slow screenshots", flush=True)
                    time.sleep(max(0.0, t0 + n / a.fps - time.monotonic()))
            except BrokenPipeError:
                raise
            except Exception as e:
                print(f"{time.strftime('%T')} browser failed ({type(e).__name__}: {e}); new one in 5 s", flush=True)
                time.sleep(5)
            finally:
                if b:
                    try:
                        b.close()
                    except Exception:
                        pass
    finally:
        ff.stdin.close()
        ff.wait(timeout=30)


if __name__ == "__main__":
    main()
