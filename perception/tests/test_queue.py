import numpy as np

from perception.lanes import Lane, drop_masked
from perception.queue import frame_states, lane_states

# One straight lane where 1 px = 1 m: stop line at v=100, far end at v=0 (100 m), motorcycle box down to v=110.
CFG = {"H": np.eye(3), "gap_m": 5,
       "lanes": [Lane("1", np.array([[0, 110], [10, 110], [10, 0], [0, 0]], np.float32), np.array([[0, 100], [10, 100]], float))]}


def car(d, cls="car"):
    """A box whose front (bottom-centre) is d metres behind the stop line."""
    v = 100 - d
    return (cls, 0.9, 3, v - 4, 7, v)


def state(dets):
    return lane_states(dets, CFG, "t")[0]


def test_empty_lane():
    s = state([])
    assert (s.count, s.queue_len, s.motorcycles, s.blocked) == (0, 0, 0, False)


def test_queue_ends_at_first_gap():
    s = state([car(1), car(6.5), car(12), car(30)])  # gaps 1, 1, then 13.5 m
    assert (s.count, s.queue_len) == (4, 3)


def test_no_queue_when_first_vehicle_is_far_from_stop_line():
    assert state([car(8), car(13)]).queue_len == 0


def test_motorcycle_past_stop_line_counts():
    s = state([car(-5, "motorcycle"), car(-4, "motorcycle"), car(3)])
    assert (s.queue_len, s.motorcycles) == (3, 2)


def test_blocked_when_queue_reaches_far_end():
    assert state([car(d) for d in range(0, 100, 5)]).blocked
    assert not state([car(d) for d in range(0, 50, 5)]).blocked


def test_box_outside_lane_ignored():
    assert state([("car", 0.9, 40, 90, 50, 99)]).count == 0


def test_drop_masked():
    dets = [car(1), ("car", 0.9, 320, 100, 340, 120)]
    assert drop_masked(dets, [[318, 98, 348, 128]]) == [car(1)]


def test_frame_states_unshifts_then_masks():
    cfg = dict(CFG, masks=[[0, 95, 10, 97]])
    # frame shifted 10 px up: a box with front at v=86 in the frame is at v=96 in the reference, inside the mask
    assert lane_states([car(4)], cfg, "t")[0].count == 1
    assert frame_states([("car", 0.9, 3, 82, 7, 86)], cfg, (0, -10), "t")[0].count == 0
