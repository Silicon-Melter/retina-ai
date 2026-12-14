import pandas as pd

from sim.supply import CAR_PER_LANE_S, MOTO_PER_LANE_S, lanes_needed


def test_lanes_from_saturation_flow_median_over_windows_rounded_up_low_confidence_left_out():
    rows = [("a", "high", MOTO_PER_LANE_S, CAR_PER_LANE_S),          # 1 + 1 = 2 lanes
            ("a", "high", 2 * MOTO_PER_LANE_S, CAR_PER_LANE_S),      # 3
            ("a", "high", 0.5 * MOTO_PER_LANE_S, 0.6 * CAR_PER_LANE_S),  # 1.1
            ("b", "low", 9.0, 9.0)]
    s = pd.DataFrame(rows, columns=["edge", "confidence", "sat_moto_per_s", "sat_other_per_s"])
    assert lanes_needed(s) == {"a": 2}


def test_osm_fix_sets_lanes_per_direction_and_keeps_the_other_side():
    from sim.supply import osm_fix
    ways = {"10": {"oneway": "yes"}, "20": {"oneway": "no"}, "30": {}}
    fix = osm_fix(ways, {"10#0": 3, "20#1": 2, "-20#0": 3, "-30#2": 2})
    assert fix["10"] == {"lanes": "3"}
    assert fix["20"] == {"lanes:forward": "2", "lanes:backward": "3", "lanes": "5"}
    assert fix["30"] == {"lanes:backward": "2", "lanes:forward": "1", "lanes": "3"}
