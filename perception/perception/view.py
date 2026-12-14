"""Register each frame to the lane file's reference view. 1654 is a PTZ camera that BMA moves: on 19 Oct at ~11:55
view B shifted by (-2, -9.5) px, and earlier it was a different view entirely. Lanes are drawn on the reference,
so a frame's boxes are moved back by the frame's offset before lane assignment, and off-view frames are skipped."""
import cv2
import numpy as np

from perception.frames import read_frames

MIN_RESPONSE = 0.15  # phase-correlation peak: view-B frames score 0.14-0.4 (night lowest), view-A frames <= 0.14
MAX_SHIFT = 20  # px


def edges(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    return cv2.GaussianBlur(cv2.Canny(g, 50, 150).astype(np.float32), (5, 5), 0)


class View:
    def __init__(self, ref_bgr):
        self.ref = edges(ref_bgr)
        self.win = cv2.createHanningWindow(self.ref.shape[::-1], cv2.CV_32F)

    @classmethod
    def from_cfg(cls, cfg):
        """Reference = per-pixel median of every 10th frame of the lane file's reference window."""
        r = cfg["reference"]
        imgs = [im for i, (_, _, im) in enumerate(read_frames(cfg["camera"], r["day"], r["from"], r["to"])) if i % 10 == 0]
        return cls(np.median(np.stack(imgs), axis=0).astype(np.uint8))

    def offset(self, img):
        """(dx, dy) of img relative to the reference, or None when img isn't this view."""
        (dx, dy), resp = cv2.phaseCorrelate(self.ref, edges(img), self.win)
        if resp < MIN_RESPONSE or np.hypot(dx, dy) > MAX_SHIFT:
            return None
        return dx, dy


def unshift(dets, off):
    """Move (cls, score, x1, y1, x2, y2) boxes from frame coordinates back to reference coordinates."""
    dx, dy = off
    return [(c, s, x1 - dx, y1 - dy, x2 - dx, y2 - dy) for c, s, x1, y1, x2, y2 in dets]
