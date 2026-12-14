from sim.paired import boot_ci, compare, others_delay, time_loss, trip
from sim.run import AMB_DEPART, CAP, run_id


def test_trip_censors_a_missing_arrival():
    assert trip({"amb_trip_s": 250.0}) == (250.0, False)
    assert trip({"amb_trip_s": None}) == (CAP - AMB_DEPART, True)


def test_compare_paired_savings():
    c = compare([300, 400, 500, 600, 700], [200, 300, 400, 500, 690])
    assert c["n"] == 5 and c["median_s"] == 100 and c["wins"] == 5
    assert c["ci"][0] <= 100 <= c["ci"][1]
    assert round(c["median_pct"]) == 20  # median of 100/300, 100/400, 100/500, 100/600, 10/700
    assert c["p"] < 0.1


def test_compare_no_difference():
    c = compare([300, 300], [300, 300])
    assert c["median_s"] == 0 and c["wins"] == 0 and c["p"] == 1.0


def test_boot_ci_constant():
    assert boot_ci([5, 5, 5]) == (5, 5)


def test_others_delay_pairs_by_id():
    assert others_delay({"a": 10, "b": 20, "x": 99}, {"a": 15, "b": 20, "y": 0}) == 2.5
    assert others_delay({"a": 1}, {"b": 1}) == 0.0


def test_time_loss_window_and_ambulance(tmp_path):
    p = tmp_path / "tripinfo.xml"
    p.write_text('<tripinfos><tripinfo id="amb" depart="900" timeLoss="50"/>'
                 '<tripinfo id="early" depart="100" timeLoss="7"/>'
                 '<tripinfo id="in" depart="900" timeLoss="12.5"/>'
                 '<tripinfo id="unfinished" depart="1400" arrival="-1" timeLoss="3"/></tripinfos>')
    assert time_loss(p) == {"in": 12.5, "unfinished": 3.0}


def test_run_id_fixed_end_suffix():
    assert run_id("planner", "mid", 3, "route1", fixed_end=True) == "planner_mid_3_inc_route1_fixed"
    assert run_id("none", "low", 0) == "none_low_0"


def test_run_id_skip_cp_suffix():
    assert run_id("planner", "mid", 3, "route1", fixed_end=True, skip_cp=(0, 2)) == "planner_mid_3_inc_route1_skip0-2_fixed"


def test_run_id_max_hold_suffix():
    assert run_id("planner", "mid", 3, "route1", fixed_end=True, max_hold={1: 30.0}) == "planner_mid_3_inc_route1_hold1x30_fixed"
