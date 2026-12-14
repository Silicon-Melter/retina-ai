"""twin.mock's scripted train: where the track crosses the road, the train's timing and its cars."""
import math

from twin.mock import CAR_M, GAP_M, Track, Train

C = {"train_speed_ms": 10.0, "train_cars": 6, "approach_m": 700.0, "past_m": 300.0}


def test_track_finds_the_crossing():
    tr = Track([(0.0, 0.0), (1000.0, 0.0), (2000.0, 0.0)], (1200.0, 3.0))
    assert math.isclose(tr.s_cross, 1200.0) and math.isclose(tr.dist, 3.0)
    x, y, h = tr.at(1500.0)
    assert (x, y) == (1500.0, 0.0) and math.isclose(h, 90.0)  # heading east


def test_train_timing_and_cars():
    tr = Track([(0.0, 0.0), (2000.0, 0.0)], (1000.0, 0.0))
    t = Train(tr, 1, 100.0, C)
    assert t.arrive_t() == 170.0                      # 700 m at 10 m/s
    length = 6 * CAR_M + 5 * GAP_M
    assert math.isclose(t.clear_t(), 100.0 + (700 + length + 8) / 10)
    cars = t.cars(t.arrive_t())                       # the front is at the road
    assert len(cars) == 6
    assert math.isclose(cars[0][0], 1000.0 - CAR_M / 2)
    assert all(math.isclose(a[0] - b[0], CAR_M + GAP_M) for a, b in zip(cars, cars[1:]))
    back = Train(tr, -1, 100.0, C).cars(170.0)        # the other way: west of the road is ahead
    assert math.isclose(back[0][0], 1000.0 + CAR_M / 2) and math.isclose(back[0][2], 270.0)
    assert not t.done(200.0) and t.done(100.0 + (700 + length + 300) / 10 + 1)
