from types import SimpleNamespace
from xml.etree import ElementTree

from sim.real_signals import draw, extra_args, scaled, write

TWO_PHASE = [(42, "GGrr"), (3, "yyrr"), (42, "rrGG"), (3, "rryy")]


def test_scaled_stretches_only_the_greens():
    out = scaled(TWO_PHASE, 180)
    assert [round(d, 1) for d, _ in out] == [87, 3, 87, 3]
    assert [s for _, s in out] == [s for _, s in TWO_PHASE]


def test_scaled_keeps_a_partly_yellow_phase_and_a_minimum_green():
    phases = [(24, "GGr"), (6, "Gyr"), (24, "rrG"), (6, "rry")]   # 'Gyr': one link still green while another clears
    assert [round(d) for d, _ in scaled(phases, 72)] == [30, 6, 30, 6]
    assert [round(d) for d, _ in scaled(phases, 10)] == [5, 6, 5, 6]   # never below 5 s of green


def test_draw_covers_the_run_and_repeats_per_seed():
    site = {"tls": ["a"], "cycles_s": [100, 400]}
    cycles, offset = draw(site, 3, 2400)
    assert sum(cycles) >= 2400 + 400 and set(cycles) <= {100.0, 400.0} and 0 <= offset <= cycles[0]
    assert draw(site, 3, 2400) == (cycles, offset)
    assert draw(site, 4, 2400) != (cycles, offset)
    assert set(draw({"tls": ["b"], "cycle_s": 180}, 0, 2400)[0]) == {180.0}


def test_write_gives_every_light_of_a_site_the_same_cycles(tmp_path):
    prog = SimpleNamespace(getPhases=lambda: [SimpleNamespace(duration=d, state=s) for d, s in TWO_PHASE])
    net = SimpleNamespace(getTLS=lambda i: SimpleNamespace(getPrograms=lambda: {"0": prog}))
    used = write(net, {"DS": {"tls": ["x", "y"], "cycles_s": [150, 300]}}, 1, tmp_path / "s.add.xml", 1000)
    root = ElementTree.parse(tmp_path / "s.add.xml").getroot()
    logics = root.findall("tlLogic")
    assert [t.get("id") for t in logics] == ["x", "y"] and {t.get("programID") for t in logics} == {"real"}
    durs = [[float(p.get("duration")) for p in t.findall("phase")] for t in logics]
    assert durs[0] == durs[1] and len(durs[0]) == 4 * len(used["DS"])
    cycle1 = sum(durs[0][:4])
    assert round(cycle1) == used["DS"][0]


def test_extra_args(tmp_path):
    path = tmp_path / "s.add.xml"
    assert extra_args({}, None, 0, path, 100) == [] and not path.exists()
    assert extra_args({"sumo_args": ["--lateral-resolution", "0.8"]}, None, 0, path, 100) == [
        "--lateral-resolution", "0.8"]
    prog = SimpleNamespace(getPhases=lambda: [SimpleNamespace(duration=d, state=s) for d, s in TWO_PHASE])
    net = SimpleNamespace(getTLS=lambda i: SimpleNamespace(getPrograms=lambda: {"0": prog}))
    cfg = {"signals": {"DS": {"tls": ["x"], "cycle_s": 100}}, "sumo_args": ["--lateral-resolution", "0.8"]}
    assert extra_args(cfg, net, 0, path, 100) == ["-a", str(path), "--lateral-resolution", "0.8"] and path.exists()
