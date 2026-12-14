import cv2
import numpy as np

from perception.view import View, unshift


def scene():
    rng = np.random.default_rng(0)
    img = np.zeros((288, 352, 3), np.uint8)
    for _ in range(60):
        x, y, w, h = rng.integers(0, 330), rng.integers(0, 270), rng.integers(5, 40), rng.integers(5, 40)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), [int(c) for c in rng.integers(60, 255, 3)], -1)
    return img


def test_offset_of_shifted_frame():
    ref = scene()
    moved = np.roll(ref, (-9, -2), axis=(0, 1))  # 2 px left, 9 px up
    dx, dy = View(ref).offset(moved)
    assert abs(dx + 2) < 0.5 and abs(dy + 9) < 0.5


def test_other_view_rejected():
    assert View(scene()).offset(np.random.default_rng(1).integers(0, 255, (288, 352, 3), dtype=np.uint8)) is None


def test_unshift():
    assert unshift([("car", 0.9, 10, 20, 30, 40)], (-2, -9)) == [("car", 0.9, 12, 29, 32, 49)]
