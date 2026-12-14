from xml.etree import ElementTree

import pandas as pd

from sim.calibrate import level_windows, merge, target_table


def test_targets_split_held_out_day_and_average_the_others(tmp_path):
    rows = [("e1", "2026-11-10", "08:00", 10, 20), ("e1", "2026-11-12", "08:00", 30, 40),
            ("e1", "2026-11-11", "08:00", 99, 99), ("e2", "2026-11-12", "13:00", 5, 5)]
    path = tmp_path / "t.csv"
    pd.DataFrame(rows, columns=["edge", "day", "window", "motorcycles", "others"]).to_csv(path, index=False)
    cal, held = target_table(path)
    assert cal.set_index(["edge", "window"]).loc[("e1", "08:00")].tolist() == [20, 30]
    assert held.edge.tolist() == ["e1"] and held.motorcycles.tolist() == [99]


def test_levels_rank_windows_by_total_on_edges_counted_in_every_window():
    cal = pd.DataFrame([("a", "08:00", 50, 50), ("a", "13:00", 10, 10), ("a", "17:30", 30, 30),
                        ("b", "13:00", 900, 900)],   # b only at 13:00: ignored, or 13:00 would rank highest
                       columns=["edge", "window", "motorcycles", "others"])
    assert level_windows(cal) == {"low": "13:00", "mid": "17:30", "high": "08:00"}


def test_merge_sorts_vehicles_and_makes_motorcycles_filter(tmp_path):
    (tmp_path / "base.xml").write_text(
        '<routes>\n<vType id="car" vClass="passenger"/>\n<vType id="motorcycle" vClass="motorcycle"/>\n'
        '<route id="r" edges="a b"/>\n<flow id="f" route="r" begin="0" end="10" period="exp(0.1)"/>\n'
        '<vehicle id="b1" depart="5.00"><route edges="a b"/></vehicle>\n'
        '<vehicle id="b2" depart="20.00"><route edges="a b"/></vehicle>\n</routes>\n')
    (tmp_path / "m.xml").write_text('<routes><vehicle id="m1" depart="10.00" type="motorcycle"><route edges="a"/></vehicle>'
                                    '</routes>')
    merge(tmp_path / "base.xml", [tmp_path / "m.xml"], tmp_path / "out.xml")
    root = ElementTree.parse(tmp_path / "out.xml").getroot()
    assert [v.get("id") for v in root.iter("vehicle")] == ["b1", "m1", "b2"]
    moto = [t for t in root.iter("vType") if t.get("id") == "motorcycle"]
    assert len(moto) == 1 and moto[0].get("latAlignment") == "arbitrary"
    assert root.find("vTypeDistribution").get("id") == "other" and root.find("flow") is not None
