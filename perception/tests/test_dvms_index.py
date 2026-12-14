import datetime as dt

import numpy as np

from scripts.dvms_index import ENTRY, ft_to_utc, readable, retime, utc_to_ft


def test_filetime_round_trip():
    t = dt.datetime(2026, 11, 10, 1, 2, 3, 456000, tzinfo=dt.timezone.utc)
    assert ft_to_utc(utc_to_ft(t)) == t


def test_retime_spreads_a_glitch_block():
    s = 10_000_000  # 1 s in FILETIME units
    good = [0, 1, 2, 3]                 # frames at 0..3 s
    glitch = [4908, 4909, 4910]         # stamps jump forward, then come back
    after = [7, 8]
    ft = np.array([x * s for x in good + glitch + after], dtype=np.uint64)
    fixed, blocks = retime(ft)
    assert blocks == [(4, 6, 4908 * s, 4910 * s)]
    assert list(fixed[:4]) == [x * s for x in good] and list(fixed[-2:]) == [7 * s, 8 * s]
    assert list(fixed[4:7]) == [4 * s, 5 * s, 6 * s]  # spread linearly between 3 s and 7 s


def test_retime_leaves_clean_stamps():
    ft = np.arange(0, 100, dtype=np.uint64) * 1_000_000
    fixed, blocks = retime(ft)
    assert blocks == [] and (fixed == ft).all()


def test_readable_drops_records_past_the_part_end():
    e = np.zeros(4, ENTRY)
    e["file"] = [1, 1, 1, 2]
    e["off"] = [500, 1000, 1900, 500]
    e["len2"] = [(400 << 1) | 1, 400 << 1, 400 << 1, 400 << 1]   # record length << 1 | key frame
    # part 1 ends at 2000: 1000 + 12 + 400 fits, 1900 + 12 + 400 doesn't
    assert readable(e, {1: 2000, 2: 10_000}).tolist() == [True, True, False, True]
