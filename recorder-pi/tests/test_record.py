import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recorder"))
import record  # noqa: E402


def jpeg(value):
    ok, buf = cv2.imencode(".jpg", np.full((32, 48, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self, *bodies):
        self.bodies = list(bodies)
        self.urls = []

    def get(self, url, timeout=None):
        self.urls.append(url)
        return FakeResponse(self.bodies.pop(0))


def new_state():
    return dict(last=None, misses=0, saved=0, skipped=0)


def run(s, tmp_path, n):
    state = new_state()
    for _ in range(n):
        record.step(s, "http://host/snap.jpg", tmp_path, "cam1", state)
    return state


def rows(tmp_path):
    index = next((tmp_path / "cam1").glob("*/index.csv"))
    return list(csv.DictReader(index.open()))


def test_saves_file_and_index_row(tmp_path):
    jpg = jpeg(100)
    state = run(FakeSession(jpg), tmp_path, 1)
    files = list((tmp_path / "cam1").glob("*/*.jpg"))
    assert len(files) == 1 and files[0].read_bytes() == jpg
    r = rows(tmp_path)
    assert len(r) == 1 and int(r[0]["bytes"]) == len(jpg) and r[0]["file"] == files[0].name
    assert state["saved"] == 1


def test_identical_pixels_saved_once(tmp_path):
    jpg = jpeg(100)
    state = run(FakeSession(jpg, jpg), tmp_path, 2)
    assert len(list((tmp_path / "cam1").glob("*/*.jpg"))) == 1
    assert state["saved"] == 1


def test_different_pixels_saved_twice(tmp_path):
    # guards the dedupe test above against passing because nothing is ever saved twice
    import time
    s = FakeSession(jpeg(100), jpeg(200))
    state = new_state()
    record.step(s, "http://host/snap.jpg", tmp_path, "cam1", state)
    time.sleep(0.002)  # distinct millisecond file names
    record.step(s, "http://host/snap.jpg", tmp_path, "cam1", state)
    assert state["saved"] == 2


def test_non_jpeg_is_a_miss(tmp_path):
    state = run(FakeSession(b"<html>not a jpeg</html>"), tmp_path, 1)
    assert state["misses"] == 1 and state["saved"] == 0
    assert not (tmp_path / "cam1").exists()


def test_backoff_after_five_misses(tmp_path):
    s = FakeSession(*[b"nope"] * 5)
    state = new_state()
    results = [record.step(s, "http://host/snap.jpg", tmp_path, "cam1", state) for _ in range(5)]
    assert results == [False] * 4 + [True]


def test_bad_cam_name_rejected():
    with pytest.raises(SystemExit):
        record.parse_args(["--cam", "../x", "--url", "http://host/snap.jpg"])
    assert record.parse_args(["--cam", "lobby-1_a", "--url", "http://host/snap.jpg"]).cam == "lobby-1_a"


def test_credentials_redacted():
    url = "http://user:s3cret@host/snap.jpg"
    msg = record.redact(f"HTTPConnectionPool: {url} timed out (user s3cret)", url)
    assert "s3cret" not in msg and "user:" not in msg
