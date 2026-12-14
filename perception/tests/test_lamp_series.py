import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lamp_series import cycles, on_intervals, otsu  # noqa: E402


def test_on_intervals_bridges_a_flashing_lamp():
    ts = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 21, 22]
    on = [1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0]       # flashes up to 5 s, off 6-19 s, on again at 20 s
    assert on_intervals(ts, [bool(v) for v in on]) == [(0, 5), (20, 21)]


def test_cycles_skip_short_blips():
    runs = [(0, 30), (100, 140), (150, 151), (200, 240)]  # a 1 s blip at 150 is not a phase start
    assert cycles(runs) == [100, 100]


def test_otsu_splits_a_shifted_night_level():
    # night: off level ~18 (street lights), on ~45; a fixed threshold of 10 would call everything on
    x = [18, 17, 19, 18, 20, 16] * 10 + [45, 44, 47, 46] * 5
    th, d = otsu(x)
    assert 20 <= th < 44 and d > 5
