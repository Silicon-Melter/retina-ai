"""H3c checks: scripts/replay_detections.py replays the planner's recorded detections into the hub, one tick a second.

Everything except reading the parquet runs without pandas or a network: the pure functions (frames_by_second,
make_ticks, make_records), run() with an injected post, sleep and clock, make_post() with a fake opener, main() with
the parquet reader replaced, and one run end to end through FastAPI's TestClient into GET /api/trafficmap on the real
1768 export. The module is imported when a test asks for the `replay` fixture.
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from http.client import RemoteDisconnected
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from conftest import AUTH, BKK
from test_trafficmap import pixel

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
SECRET = "s3cret-replay-token"  # the token of the replay's own tests; the hub under test uses conftest's AUTH


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sys.modules.pop("replay_detections", None)
    import replay_detections

    yield replay_detections
    sys.modules.pop("replay_detections", None)


class FakeTime:
    """clock() and sleep() for a run that takes no real time: sleeping moves the clock."""

    def __init__(self):
        self.t = 0.0

    def clock(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def row(ts, sec, cls="car", score=0.9, x1=10.0, y1=20.0, x2=30.0, y2=40.0):
    """One row of a camera's parquet, as a tuple in the file's column order."""
    return (ts, sec, cls, score, x1, y1, x2, y2)


BOX = [10.0, 20.0, 30.0, 40.0, "car", 0.9]  # what row() with the defaults becomes
EMPTY_TICK = [("1768", None, [])]


def run_ticks(replay, count, post):
    """run() over `count` empty ticks of one camera on a fake clock; returns (its result, the fake time)."""
    fake = FakeTime()
    result = replay.run([EMPTY_TICK] * count, post, fake.sleep, fake.clock)
    return result, fake


# --- the frame of each second -------------------------------------------------------------------------------------

def test_each_second_takes_the_first_frame_at_or_after_it(replay):
    rows = [row("t0", 0.2), row("t1", 1.1), row("t3", 3.4), row("t4", 4.0), row("t4", 4.0, "bus")]
    by_second = replay.frames_by_second(rows)
    assert {k: ts for k, (ts, boxes) in by_second.items()} == {0: "t0", 1: "t1", 2: "t3", 3: "t3", 4: "t4"}
    assert [len(boxes) for ts, boxes in by_second.values()] == [1, 1, 1, 1, 2]  # rows with one ts are one frame
    assert 5 not in by_second  # nothing at or after second 5
    assert replay.frames_by_second([row("x", 4.5)]).keys() == {0, 1, 2, 3, 4}  # a frame at 4.5 s is the last second 4


def test_rows_can_be_tuples_or_dicts_and_come_in_any_order(replay):
    rows = [row("t1", 1.1, "bus", 0.5, 1.0, 2.0, 3.0, 4.0), row("t0", 0.2), row("t1", 1.1)]
    as_dicts = [dict(zip(replay.COLUMNS, r)) for r in rows]
    assert replay.frames_by_second(as_dicts) == replay.frames_by_second(rows) == replay.frames_by_second(iter(rows))
    assert replay.frames_by_second(rows)[1][0] == "t1"
    assert replay.frames_by_second([]) == {}


def test_boxes_under_0_3_are_dropped_and_numbers_are_rounded(replay):
    rows = [row("t0", 0.2, "car", 0.8764, 207.64, 151.649, 246.54, 188.06),
            row("t0", 0.2, "motorcycle", 0.3, -0.34, 0.0, 5.0, 6.04),
            row("t0", 0.2, "bus", 0.2999, 1, 2, 3, 4),
            row("t1", 1.2, "car", 0.1, 1, 2, 3, 4)]
    by_second = replay.frames_by_second(rows)
    assert by_second[0] == ("t0", [[207.6, 151.6, 246.5, 188.1, "car", 0.876],
                                   [-0.3, 0.0, 5.0, 6.0, "motorcycle", 0.3]])
    assert by_second[1] == ("t1", [])  # a frame left with no box is still a frame


def test_a_tick_has_every_camera_and_a_camera_without_a_frame_has_no_boxes(replay):
    frames = {"1768": replay.frames_by_second([row("a", 0.2), row("b", 1.1), row("c", 2.5)]),
              "1506": replay.frames_by_second([row("x", 0.5)])}
    assert replay.make_ticks(frames, 1, 3) == [  # seconds 1, 2 and 3
        [("1768", "b", [BOX]), ("1506", None, [])],
        [("1768", "c", [BOX]), ("1506", None, [])],
        [("1768", None, []), ("1506", None, [])]]
    assert replay.make_ticks(frames, 0, 1) == [[("1768", "a", [BOX]), ("1506", "x", [BOX])]]
    assert replay.make_ticks(frames, 5, 0) == []


def test_make_records_shape(replay):
    now = datetime(2026, 11, 1, 7, 20, 0, 123456, tzinfo=timezone.utc)
    tick = [("1768", "2026-10-19T09:00:01.215+07:00", [BOX]), ("1506", None, [])]
    first, second = replay.make_records(tick, now)
    assert first == {"timestamp": "2026-11-01T14:20:00.123+07:00", "source": "1768", "event": "detections",
                     "frame_size": [352, 288], "boxes": [BOX], "feed": "replay",
                     "recorded_at": "2026-10-19T09:00:01.215+07:00"}
    assert list(first) == ["timestamp", "source", "event", "frame_size", "boxes", "feed", "recorded_at"]
    assert second == {"timestamp": "2026-11-01T14:20:00.123+07:00", "source": "1506", "event": "detections",
                      "frame_size": [352, 288], "boxes": [], "feed": "replay"}  # still sent: online, no vehicles
    assert first["frame_size"] is not second["frame_size"]  # no shared list between records


# --- pacing and failures ------------------------------------------------------------------------------------------

def test_the_ticks_are_paced_on_the_clock_not_on_the_posts(replay):
    times = []

    def post(records):
        times.append(fake.t)
        fake.t += 0.4  # every POST takes 0.4 s
        return 200

    fake = FakeTime()
    assert replay.run([EMPTY_TICK] * 5, post, fake.sleep, fake.clock) == (5, False)
    assert times == pytest.approx([0, 1, 2, 3, 4])  # N ticks take N seconds, however long a POST takes


def test_a_slow_post_makes_the_next_ticks_catch_up_without_drifting(replay):
    times = []

    def post(records):
        times.append(fake.t)
        if len(times) == 2:
            fake.t += 2.5
        return 200

    fake = FakeTime()
    replay.run([EMPTY_TICK] * 5, post, fake.sleep, fake.clock)
    assert times == pytest.approx([0, 1, 3.5, 3.5, 4])


def test_a_failed_post_is_reported_and_the_replay_carries_on(replay, capsys):
    answers = iter([200, 500, OSError("boom"), 200, 401, 599, 200])

    def post(records):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    result, fake = run_ticks(replay, 7, post)
    assert result == (3, False)
    assert capsys.readouterr().out.splitlines() == [
        "tick 1: POST failed: 500 Internal Server Error", "tick 2: POST failed: OSError",
        "tick 4: POST failed: 401 Unauthorized", "tick 5: POST failed: 599 unexpected status"]


def test_ten_failures_in_a_row_stop_the_replay(replay, capsys):
    calls = []

    def post(records):
        calls.append(1)
        return 401

    result, fake = run_ticks(replay, 30, post)
    assert result == (0, True) and len(calls) == 10
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 11 and lines[-1] == "stopping: 10 POSTs failed in a row"


def test_a_success_resets_the_count_of_failures(replay):
    statuses = iter(([401] * 9 + [200]) * 3)
    result, fake = run_ticks(replay, 30, lambda records: next(statuses))
    assert result == (3, False)


# --- the token ----------------------------------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    """Stands in for urllib's opener: answers with a status or raises the outcome it was given."""

    def __init__(self, outcome=200):
        self.outcome = outcome
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return FakeResponse(self.outcome)


def test_make_post_sends_the_records_with_the_token_in_an_unredirected_header(replay):
    opener = FakeOpener(200)
    post = replay.make_post("http://100.64.0.1:8001/", SECRET, opener=opener)
    assert post([{"source": "1768"}]) == 200
    (request,) = opener.requests
    assert (request.full_url, request.get_method()) == ("http://100.64.0.1:8001/api/ingest", "POST")
    assert request.get_header("Authorization") == f"Bearer {SECRET}"
    assert "Authorization" not in request.headers  # unredirected: a redirect must not carry the token elsewhere
    assert request.get_header("Content-type") == "application/json"
    assert json.loads(request.data) == [{"source": "1768"}]


def test_an_http_error_is_a_status_not_an_exception(replay):
    post = replay.make_post("http://hub:8001", SECRET, opener=FakeOpener(HTTPError("u", 401, "Unauthorized", {}, None)))
    assert post([]) == 401


@pytest.mark.parametrize("outcome", [
    URLError(f"[Errno 111] Connection refused (Authorization: Bearer {SECRET})"),
    HTTPError("http://hub:8001/api/ingest", 401, f"Bearer {SECRET} is not valid", {}, None),
    HTTPError("http://hub:8001/api/ingest", 599, SECRET, {}, None),
    RemoteDisconnected(SECRET), TimeoutError(SECRET), 200, 500],
    ids=["URLError", "401", "unknown status", "RemoteDisconnected", "TimeoutError", "200", "500"])
def test_the_token_is_never_printed_even_on_an_error(replay, capsys, outcome):
    post = replay.make_post("http://hub:8001", SECRET, opener=FakeOpener(outcome))
    result, fake = run_ticks(replay, 12, post)
    out, err = capsys.readouterr()
    assert SECRET not in out + err
    assert (out != "") == (outcome != 200)  # a success prints nothing; every failure says something


# --- main ---------------------------------------------------------------------------------------------------------

ROWS = [row("2026-10-19T09:00:00.183+07:00", 0.183, "car", 0.934, 207.64, 151.6, 246.5, 188.1),
        row("2026-10-19T09:00:00.183+07:00", 0.183, "motorcycle", 0.796, 205.5, 185.8, 223.5, 206.6),
        row("2026-10-19T09:00:01.215+07:00", 1.215), row("2026-10-19T09:00:03.180+07:00", 3.18)]


@pytest.fixture
def det_dir(replay, monkeypatch, tmp_path):
    """A folder with an (empty) 1768.parquet whose rows load_rows is told to be ROWS, and no hub in the environment."""
    (tmp_path / "1768.parquet").touch()
    monkeypatch.setattr(replay, "load_rows", lambda path: iter(ROWS))
    monkeypatch.delenv("HUB_INGEST_URL", raising=False)
    monkeypatch.delenv("RETINA_INGEST_TOKEN", raising=False)
    return tmp_path


def test_the_default_cameras_are_the_exported_ones(replay):
    assert "1768" in replay.default_cams() and "segments" not in replay.default_cams()
    assert replay.default_cams() == sorted(p.stem for p in (ROOT / "hub" / "cams").glob("*.json"))


def test_a_dry_run_prints_the_ticks_and_the_first_record_and_posts_nothing(replay, det_dir, monkeypatch, capsys):
    monkeypatch.setattr(replay, "make_post", lambda *args, **kw: pytest.fail("a dry run must not post"))
    replay.main(["--det-dir", str(det_dir), "--minutes", "0.05", "--dry-run"])  # 3 ticks, every exported camera
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "3 ticks from second 0 of the recording; cameras: 1768 (3 with a frame)"
    first = json.loads(lines[1])
    assert len(lines) == 2 and first.pop("timestamp").endswith("+07:00")
    assert first == {"source": "1768", "event": "detections", "frame_size": [352, 288], "feed": "replay",
                     "boxes": [[207.6, 151.6, 246.5, 188.1, "car", 0.934],
                               [205.5, 185.8, 223.5, 206.6, "motorcycle", 0.796]],
                     "recorded_at": "2026-10-19T09:00:00.183+07:00"}


def test_start_s_moves_the_window_into_the_recording(replay, det_dir, capsys):
    replay.main(["--cams", "1768", "--det-dir", str(det_dir), "--minutes", "0.05", "--start-s", "2", "--dry-run"])
    lines = capsys.readouterr().out.splitlines()  # seconds 2, 3, 4: the frames of second 3.18, 3.18 and none
    assert lines[0] == "3 ticks from second 2 of the recording; cameras: 1768 (2 with a frame)"
    assert json.loads(lines[1])["recorded_at"] == "2026-10-19T09:00:03.180+07:00"


def test_main_warns_about_a_camera_the_hub_does_not_know(replay, det_dir, capsys):
    (det_dir / "1506.parquet").touch()
    replay.main(["--cams", "1768", "1506", "--det-dir", str(det_dir), "--minutes", "0.02", "--dry-run"])
    assert "no hub/cams/1506.json" in capsys.readouterr().out


def test_main_needs_the_hub_address_and_the_token_but_not_for_a_dry_run(replay, det_dir):
    with pytest.raises(SystemExit) as stop:
        replay.main(["--cams", "1768", "--det-dir", str(det_dir)])
    assert "HUB_INGEST_URL" in str(stop.value) and "RETINA_INGEST_TOKEN" in str(stop.value)
    replay.main(["--cams", "1768", "--det-dir", str(det_dir), "--dry-run"])


def test_main_stops_on_a_camera_with_no_file(replay, det_dir):
    with pytest.raises(SystemExit) as stop:
        replay.main(["--cams", "1768", "9999", "--det-dir", str(det_dir), "--dry-run"])
    assert "9999.parquet" in str(stop.value)


def test_main_has_nothing_to_replay_for_less_than_a_second(replay, det_dir):
    with pytest.raises(SystemExit) as stop:
        replay.main(["--cams", "1768", "--det-dir", str(det_dir), "--minutes", "0", "--dry-run"])
    assert "nothing to replay" in str(stop.value)


def test_main_exits_with_1_when_the_replay_was_stopped(replay, det_dir, monkeypatch):
    monkeypatch.setenv("HUB_INGEST_URL", "http://hub:8001")
    monkeypatch.setenv("RETINA_INGEST_TOKEN", SECRET)
    monkeypatch.setattr(replay, "make_post", lambda url, token: None)
    monkeypatch.setattr(replay, "run", lambda ticks, post: (4, True))
    with pytest.raises(SystemExit) as stop:
        replay.main(["--cams", "1768", "--det-dir", str(det_dir), "--minutes", "0.1"])
    assert stop.value.code == 1


def test_main_posts_to_the_hub_of_the_environment(replay, det_dir, monkeypatch, capsys):
    made, posted = [], []

    def make_post(url, token):
        made.append((url, token))
        return lambda records: posted.append(records) or 200

    monkeypatch.setattr(replay, "make_post", make_post)
    monkeypatch.setenv("HUB_INGEST_URL", "http://hub:8001")
    monkeypatch.setenv("RETINA_INGEST_TOKEN", SECRET)
    replay.main(["--cams", "1768", "--det-dir", str(det_dir), "--minutes", "0.02"])  # one tick
    assert made == [("http://hub:8001", SECRET)]
    assert [[r["source"] for r in body] for body in posted] == [["1768"]]
    out, err = capsys.readouterr()
    assert SECRET not in out + err and "1 of 1 ticks sent" in out


# --- end to end ---------------------------------------------------------------------------------------------------

SEGMENT = "1768:25715013#0"  # Somdet Phra Pinklao Road: 3 lanes, about 73 m; the middle of each lane snaps to it


def test_70_ticks_of_synthetic_1768_rows_show_on_the_traffic_map_and_nowhere_else(replay, hub, ingest, public, tmp_path,
                                                                                    monkeypatch):
    monkeypatch.delenv("TRAFFICMAP_DIR", raising=False)  # the real hub/cams
    camera = hub.trafficmap.cameras["1768"]
    features = json.loads((ROOT / "hub" / "cams" / "segments.geojson").read_text(encoding="utf-8"))["features"]
    lanes = next(f for f in features if f["properties"]["id"] == SEGMENT)["properties"]["lanes"]
    boxes = []  # one vehicle in the middle of each lane: its bottom centre is the lane's ground point
    for lane in lanes:
        lon, lat = lane["line"][len(lane["line"]) // 2]
        u, v = pixel(*hub.trafficmap.to_m(camera["origin"], lat, lon), camera["H"])
        boxes.append((u - 8, v - 20, u + 8, v))
    assert len(boxes) == 3
    start = datetime(2026, 10, 19, 9, 0, 0, tzinfo=BKK)
    rows = {"1768": [], "1506": []}  # 1506 has no export in hub/cams: the hub ignores it quietly
    for k in range(70):
        ts = (start + timedelta(seconds=k, milliseconds=200)).isoformat(timespec="milliseconds")
        rows["1768"] += [(ts, k + 0.2, "car", 0.9, *box) for box in boxes] + [(ts, k + 0.2, "car", 0.2, 5, 5, 20, 20)]
        rows["1506"].append((ts, k + 0.2, "car", 0.9, 100, 100, 120, 130))
    frames = {cam: replay.frames_by_second(r) for cam, r in rows.items()}
    ticks = replay.make_ticks(frames, 0, 70)

    def post(records):
        return ingest.post("/api/ingest", json=records, headers=AUTH).status_code

    fake = FakeTime()
    assert replay.run(ticks, post, fake.sleep, fake.clock) == (70, False)
    assert fake.t == pytest.approx(69)

    body = ingest.get("/api/trafficmap", headers=AUTH).json()
    assert body["source"] == "replay" and [c["id"] for c in body["cameras"]] == ["1768"]
    assert body["cameras"][0]["online"] is True
    segment = next(s for s in body["segments"] if s["id"] == SEGMENT)
    assert (segment["vehicles"], segment["queue"], segment["level"]) == (3, 0, "free")  # the 0.2 score box is dropped
    assert sum(s["vehicles"] for s in body["segments"]) == 3
    assert public.get("/api/logs").json() == {} and not list((tmp_path / "logs").rglob("*"))  # nothing reached the logs
    assert ingest.get("/api/latest").json() == {}
