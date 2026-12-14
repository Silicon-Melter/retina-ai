"""Reads the RTSP relay in a background thread and keeps only the newest frame, so detection never lags behind."""

import logging
import os
import threading
import time

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
import cv2  # noqa: E402  (must come after the env var above)

log = logging.getLogger("capture")


class LatestFrameReader:
    def __init__(self, url):
        self.url = url
        self._cond = threading.Condition()
        self._frame = None
        self._ts = 0.0  # wall time the frame arrived
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    def get(self, after_seq, timeout=5.0):
        """Block until a frame newer than after_seq exists. Returns (frame, ts, seq) or None on timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > after_seq, timeout=timeout):
                return None
            return self._frame, self._ts, self._seq

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3)

    def _run(self):
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                log.warning("cannot open %s, retrying in 2 s", self.url)
                self._stop.wait(2)
                continue
            log.info("opened %s (%dx%d @ %.1f fps)", self.url, cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                     cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FPS))
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    log.warning("stream ended, reconnecting")
                    break
                with self._cond:
                    self._frame, self._ts, self._seq = frame, time.time(), self._seq + 1
                    self._cond.notify_all()
            cap.release()
            self._stop.wait(1)
