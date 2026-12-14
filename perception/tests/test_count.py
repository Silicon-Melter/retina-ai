import pandas as pd

from perception.count import counts, crossings, track


def boxes(rows):
    """rows: (frame, cls, x1, y1, x2, y2) -> detection frame as archive_detect writes it."""
    return pd.DataFrame([(f, f"2026-11-11T08:00:{f:02d}.000+07:00", c, 0.9, x1, y1, x2, y2) for f, c, x1, y1, x2, y2 in rows],
                        columns=["frame", "t", "cls", "score", "x1", "y1", "x2", "y2"])


def test_two_vehicles_side_by_side_keep_their_tracks():
    # two motorcycles moving down side by side, 10 px a frame
    rows = [(f, "motorcycle", 100, 10 * f, 140, 10 * f + 60) for f in range(6)]
    rows += [(f, "motorcycle", 150, 10 * f, 190, 10 * f + 60) for f in range(6)]
    t = track(boxes(rows))
    assert t.groupby("track").size().tolist() == [6, 6]


def test_a_gap_up_to_max_gap_keeps_the_track_and_a_longer_one_starts_a_new_one():
    rows = [(f, "car", 900, 0, 1000, 100) for f in range(13)]                         # a parked car in every frame
    rows += [(f, "car", 0, 2 * f, 100, 2 * f + 100) for f in (0, 1, 2, 5, 6, 11, 12)]  # unseen 3-4, then 7-10
    t = track(boxes(rows), max_gap=3)
    assert t.groupby("track").size().sort_values().tolist() == [2, 5, 13]
    t = track(boxes([(f, "car", 0, 0, 100, 100) for f in (0, 1)] + [(f, "car", 500, 0, 600, 100) for f in (2,)]))
    assert t.track.nunique() == 2   # no overlap: a new vehicle, not the same one


def test_crossings_count_each_track_once_with_direction_and_majority_class():
    # car going down across y = 100 (line from x 0 to 400), wobbling back over it once; a bus going up; one beside the line
    rows = [(f, "car" if f != 2 else "truck", 100, y, 160, y + 50) for f, y in enumerate([20, 40, 60, 45, 70, 90])]
    rows += [(f, "bus", 250, y, 330, y + 80) for f, y in enumerate([60, 40, 20, 0, -10, -20])]
    rows += [(f, "car", 500, y, 560, y + 50) for f, y in enumerate([20, 40, 60, 80, 100, 120])]   # x 530: off the segment
    c = crossings(track(boxes(rows)), ((0, 100), (400, 100)))
    assert sorted((cls, d) for _, _, cls, d in c) == [("bus", -1), ("car", 1)]
    n = counts(c)
    assert n.n.sum() == 2 and set(n.direction) == {1, -1}
