import math
from types import SimpleNamespace

from twin.record import chase

LAT, M = 13.75, 110574  # the fake ambulance drives north from here; metres per degree of latitude


def run(track, **kw):
    """The chase camera over a track [(metres north, heading deg)] -> [(camera centre in metres north, bearing)]."""
    it = iter(track)
    stage = SimpleNamespace(fps=24, b=SimpleNamespace(js=lambda _: dict(zip(("lon", "lat", "angle"), next(it)))))
    cam, out = chase(ahead_m=0, **kw), []
    for _ in track:
        v = cam(0, stage)
        out.append(((v["lat"] - LAT) * M, v["bearing"]))
    return out


def test_chase_does_not_lag_at_a_steady_speed():
    track = [(100.5, LAT + 6 * k / M, 0) for k in range(72)]  # 6 m a frame
    views = run(track)
    assert all(abs(c - 6 * k) < 0.01 for k, (c, _) in enumerate(views))


def test_chase_softens_a_sudden_stop_and_comes_back():
    north = [6 * k for k in range(24)] + [6 * 23] * 96  # 6 m a frame, then a dead stop
    views = run([(100.5, LAT + n / M, 0) for n in north])
    c = [v[0] for v in views]
    accel = [abs(c[k + 1] - 2 * c[k] + c[k - 1]) for k in range(1, len(c) - 1)]
    assert max(accel) < 2  # the ambulance's own change is 6 m a frame, all in one frame
    assert max(c) - north[-1] < 15 and abs(c[-1] - north[-1]) < 0.05  # runs on 13 m (144 m/s before), then back


def test_chase_turns_without_a_snap():
    views = run([(100.5, LAT, 0)] * 12 + [(100.5, LAT, 90)] * 96)
    b = [v[1] for v in views]
    assert max(abs(b[k + 1] - b[k]) for k in range(len(b) - 1)) < 4  # the heading itself jumps 90 degrees
    assert abs(b[-1] - 90) < 1 and max(b) < 91
    assert math.isclose(run([(100.5, LAT, 350)] * 2 + [(100.5, LAT, 10)] * 96)[-1][1], 370, abs_tol=1)  # the short way
