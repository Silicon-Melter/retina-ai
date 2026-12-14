import pytest

from planner.signals import serve_state, transition


def test_serve_state():
    assert serve_state(5, [1, 3]) == "rGrGr"


@pytest.mark.parametrize("approach", [[], [3], [-1]])
def test_serve_state_bad_approach(approach):
    with pytest.raises(ValueError):
        serve_state(3, approach)


def test_transition_basic():
    assert transition("GGrr", "rrGG", 3.0) == [("yyrr", 3.0), ("rrrr", 2.0), ("rrGG", 0.0)]


def test_transition_keeps_shared_green():
    assert transition("GgrG", "GrGG", 4.0) == [("GyrG", 4.0), ("GrrG", 2.0), ("GrGG", 0.0)]


def test_transition_no_losing():
    assert transition("rrGG", "GGGG", 3.0) == [("GGGG", 0.0)]


def test_transition_no_allred():
    assert transition("GGrr", "rrGG", 3.0, allred=0) == [("yyrr", 3.0), ("rrGG", 0.0)]


def test_transition_yellow_not_green():
    assert transition("yyrr", "rrGG", 3.0) == [("rrGG", 0.0)]


def test_transition_length_mismatch():
    with pytest.raises(ValueError):
        transition("Gr", "rGr", 3.0)


def test_transition_intermediate_green_only_if_green_in_both():
    states = ["GGrr", "rrGG", "GrGr", "rGrG", "grgr", "rrrr", "GGGG"]
    for cur in states:
        for tgt in states:
            for s, _ in transition(cur, tgt, 3.0)[:-1]:
                for k, ch in enumerate(s):
                    if ch in "Gg":
                        assert cur[k] in "Gg" and tgt[k] in "Gg"
