import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e4_counts  # noqa: E402

CFG = {"days": ["d1", "d2"], "windows": ["08:00"], "window_min": 15, "hand_day": "d1", "hand_min": 5,
       "lines": {"A": {"site": "S", "channel": 1, "directions": {-1: {"sumo_edge": "e1"}, 1: {"sumo_edge": None}}},
                 "B": {"site": "S", "channel": 1, "directions": {1: {"sumo_edge": "e2"}}}}}


def test_targets_correct_by_hand_ratio_drop_thin_windows_and_scale(tmp_path, monkeypatch):
    monkeypatch.setattr(e4_counts, "OUT", tmp_path)
    rows = [("A", "d1", "08:00", -1, "motorcycle", s) for s in (10, 20, 400, 500)]   # 2 in the hand minutes, 4 in all
    rows += [("A", "d1", "08:00", -1, "other", s) for s in (30, 600)]                # 1 in the hand minutes
    rows += [("A", "d2", "08:00", -1, "motorcycle", s) for s in (1, 2, 3)]
    rows += [("B", "d1", "08:00", 1, "other", s) for s in (5, 6)]
    pd.DataFrame(rows, columns=["line", "day", "window", "direction", "cls", "s"]).to_csv(tmp_path / "counts.csv", index=False)
    pd.DataFrame([("S", 1, "d1", "08:00", 900.0), ("S", 1, "d2", "08:00", 600.0)],
                 columns=["site", "channel", "day", "window", "covered_s"]).to_csv(tmp_path / "coverage.csv", index=False)
    hand = tmp_path / "hand"
    hand.mkdir()
    pd.DataFrame([("A", "08:00", -1, 3, 2, "x", "")],   # hand 3 motorcycles vs counter 2, 2 others vs 1
                 columns=["line", "window", "direction", "motorcycles", "other_vehicles", "counter_person", "notes"]
                 ).to_csv(hand / "handcounts.csv", index=False)
    out = e4_counts.targets(CFG, hand).set_index(["edge", "day"])
    assert set(out.index) == {("e1", "d1"), ("e2", "d1")}          # d2 has 600 s < 720 s: dropped; +1 of A unmapped
    assert out.loc[("e1", "d1"), "motorcycles"] == 4 * 1.5
    assert out.loc[("e1", "d1"), "others"] == 2 * 2.0
    assert out.loc[("e2", "d1"), "others"] == 2 * 2.0                # no hand count on B: pooled others ratio 2/1
    assert out.loc[("e2", "d1"), "motorcycles"] == 0
