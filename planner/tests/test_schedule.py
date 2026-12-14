import math
from dataclasses import replace

import pytest

from planner.schedule import CHAIN_KW, CPIn, chained, clear_time, schedule, useful_hold


def test_single_cp():
    (p,) = schedule([CPIn(60, 10, 0, 0.5)], now=0)
    assert p.arrive_s == pytest.approx(60)
    assert p.green_s == pytest.approx(35)
    assert p.delay_s == pytest.approx(0)
    assert p.capped is False


def test_late_delay_carries():
    p0, p1 = schedule([CPIn(10, 20, 0, 0.5), CPIn(30, 0, 100, 0.5)], now=0)
    assert (p0.arrive_s, p0.green_s, p0.delay_s) == pytest.approx((45, 0, 35))
    assert (p1.arrive_s, p1.green_s, p1.delay_s) == pytest.approx((75, 70, 0))


def test_spillback_pulls_next_green_earlier():
    p0, p1 = schedule([CPIn(100, 30, 0, 0.5), CPIn(20, 0, 5, 0.5)], now=0)
    assert (p0.green_s, p0.arrive_s) == pytest.approx((35, 100))
    assert (p1.green_s, p1.arrive_s) == pytest.approx((65, 120))


def test_hold_cap():
    (p,) = schedule([CPIn(300, 100, 0, 0.5)], now=0)
    assert p.green_s == pytest.approx(210)
    assert p.delay_s == pytest.approx(115)
    assert p.arrive_s == pytest.approx(415)
    assert p.capped is True


def test_spill_bound_never_before_now():
    plans = schedule([CPIn(5, 0, 0, 0.5), CPIn(5, 0, 0, 0.5)], now=100)
    assert plans[0].green_s == pytest.approx(100)
    assert plans[1].green_s == pytest.approx(105)
    assert all(p.green_s >= 100 for p in plans)


def test_bad_input():
    with pytest.raises(ValueError):
        schedule([CPIn(10, 1, 0, 0.0)], now=0)
    assert schedule([], now=0) == []


BASE = [CPIn(80, 8, 20, 0.5), CPIn(40, 5, 10, 0.5), CPIn(60, 12, 30, 1.0)]


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("extra", [1, 5, 20, 60])
def test_monotone(k, extra):
    bumped = list(BASE)
    bumped[k] = replace(BASE[k], queue_veh=BASE[k].queue_veh + extra)
    base, more = schedule(BASE, now=0), schedule(bumped, now=0)
    assert all(m.arrive_s >= b.arrive_s - 1e-9 for m, b in zip(more, base))
    # nothing late (travel times longer than any clear time), nothing capped: arrivals unchanged, greens only earlier
    far = [replace(c, tt_s=c.tt_s + 200) for c in BASE]
    far_bumped = [replace(c, tt_s=c.tt_s + 200) for c in bumped]
    kw = dict(now=0, hold_cap=1e9)
    base, more = schedule(far, **kw), schedule(far_bumped, **kw)
    assert all(b.delay_s == 0 for b in base + more)
    for m, b in zip(more, base):
        assert m.arrive_s == pytest.approx(b.arrive_s)
        assert m.green_s <= b.green_s + 1e-6


def test_green_since_keeps_spill_bound():
    # CP0 went green at t=10 and stays so; at now=100 CP1's bound is 10 + 20 + 5/0.5 = 40 -> green now
    plans = schedule([CPIn(50, 0, 0, 0.5, green_since=10.0), CPIn(20, 0, 5, 0.5)], now=100)
    assert plans[0].green_s == 10.0 and plans[0].arrive_s == pytest.approx(150)
    assert plans[1].green_s == pytest.approx(100)


def test_green_since_remaining_queue_delays():
    # already green, 40 cars still ahead: they need 2 + 80 + 3 = 85 s from now, more than the 10 s drive
    plans = schedule([CPIn(10, 40, 0, 0.5, green_since=0.0)], now=50)
    assert plans[0].arrive_s == pytest.approx(135)


def test_per_cp_hold_cap_overrides_the_default():
    # clear = 2 + 40/0.5 + 3 = 85 s; CP 0 capped at 30 s: green 30 s before the free arrival at 100, 55 s delay
    a, b = schedule([CPIn(tt_s=100, queue_veh=40, free_veh=0, sat_vps=0.5, hold_cap=30),
                     CPIn(tt_s=100, queue_veh=40, free_veh=1e9, sat_vps=0.5)], now=0)
    assert (a.green_s, a.delay_s, a.capped) == (70, 55, True)
    assert (b.delay_s, b.capped) == (0, False) and b.arrive_s == 255


INF = math.inf
VARIED = [
    [CPIn(60, 10, 0, 0.5)],
    [CPIn(10, 20, 0, 0.5), CPIn(30, 0, 100, 0.5)],
    [CPIn(300, 100, 0, 0.5), CPIn(5, 3, 2, 1.0, hold_cap=20.0), CPIn(40, 6, 50, 1.0)],
    [CPIn(100, 20, 5, 0.5, green_since=10.0), CPIn(20, 8, 5, 0.5)],
]


@pytest.mark.parametrize("cps", VARIED)
def test_exit_unlimited_equals_today(cps):
    explicit = [replace(c, exit_free=INF, exit_rate=INF) for c in cps]
    assert schedule(cps, now=20) == schedule(explicit, now=20)
    for c in cps:
        assert clear_time(c) == 2 + c.queue_veh / c.sat_vps + 3


def test_exit_full_slows_discharge():
    c = CPIn(100, 20, 0, 1.0, exit_free=5, exit_rate=0.25)
    assert clear_time(c) == pytest.approx(70.0)  # 2 + 5 / 1 + 15 / 0.25 + 3
    (p,) = schedule([c], now=0)
    assert (p.green_s, p.delay_s) == pytest.approx((30, 0))


def test_exit_rate_above_sat_changes_nothing():
    fast = CPIn(100, 20, 0, 1.0, exit_free=5, exit_rate=5.0)
    assert clear_time(fast) == clear_time(replace(fast, exit_rate=INF)) == pytest.approx(2 + 20 / 1.0 + 3)


def test_exit_rate_must_be_positive():
    with pytest.raises(ValueError):
        schedule([CPIn(10, 1, 0, 1.0, exit_rate=0.0)], now=0)
    with pytest.raises(ValueError):
        schedule([CPIn(10, 1, 0, 1.0, exit_rate=-1.0)], now=0)


def test_less_exit_space_never_arrives_earlier():
    arrives = []
    for free in (INF, 20, 5, 0):  # shrinking space
        (p,) = schedule([CPIn(40, 20, 0, 1.0, exit_free=free, exit_rate=0.25)], now=0)
        arrives.append(p.arrive_s)
    assert arrives == sorted(arrives) and arrives[-1] > arrives[0]


def test_chain_options_change_nothing_without_room_or_long_queues():
    assert schedule(BASE, now=0, **CHAIN_KW) == schedule(BASE, now=0)


def test_chain_greens_the_next_light_first():
    # CP 0: 30 cars, 65 s to flush, green at 100 - 65 = 35. The link to CP 1 takes 5 more cars before its fullest lane
    # blocks the entry, and its queue's tail starts moving 10 s after CP 1's green: green by 35 + 5 / 0.5 - 10 = 35
    cps = [CPIn(100, 30, 0, 0.5), CPIn(20, 0, 5, 0.5, room_veh=5, lag_s=10)]
    assert chained(cps, 0) and not chained(cps, 1)
    p0, p1 = schedule(cps, now=0)
    assert (p0.green_s, p1.green_s) == pytest.approx((35, 35))
    old = schedule([replace(c, room_veh=None) for c in cps], now=0)
    assert old[1].green_s == pytest.approx(35 + 20 + 5 / 0.5)  # today's rule: the released cars' travel time later
    late = schedule([cps[0], replace(cps[1], lag_s=60)], now=0)
    assert late[1].green_s == pytest.approx(0)                 # never before now


def test_chain_leaves_the_next_green_alone_when_the_queue_fits():
    cps = [CPIn(100, 30, 0, 0.5), CPIn(20, 0, 5, 0.5, room_veh=30, lag_s=10)]
    assert not chained(cps, 0)
    assert schedule(cps, now=0)[1].green_s == pytest.approx(120 - 5)  # its own queue only


def test_hold_count_adds_the_time_off_between_holds():
    cps = [CPIn(300, 100, 0, 0.5)]                             # 205 s to flush, 90 s a hold
    assert schedule(cps, now=0)[0].delay_s == pytest.approx(115)
    (p,) = schedule(cps, now=0, off_s=35)
    assert (p.holds, p.delay_s) == (3, pytest.approx(115 + 2 * 35))
    (p,) = schedule(cps, now=0, off_s=35, near_s=40)           # the last 40 s need no new hold: 165 s in 2 holds
    assert (p.holds, p.delay_s) == (2, pytest.approx(115 + 35))
    (p,) = schedule([CPIn(300, 57.5, 0, 0.5)], now=0, off_s=35, near_s=40)  # 120 s: one hold and the near rule
    assert (p.holds, p.delay_s) == (1, pytest.approx(30))
    (p,) = schedule(cps, now=0, off_s=35, hold_cap=math.inf)
    assert (p.holds, p.delay_s) == (1, pytest.approx(0))


def test_useful_hold_is_shorter_when_chained():
    # CP 0's cars leave only while CP 1 is green too; of CP 1's 90 s, 30 s go to its start lag and 20 s to the
    # ambulance's way there, and the link's room is worth 10 / 0.5 = 20 s: 60 s of each hold are useful
    cps = [CPIn(300, 100, 0, 0.5), CPIn(20, 0, 0, 0.5, room_veh=10, lag_s=30)]
    assert useful_hold(cps, 0, 90, 90) == pytest.approx(60)
    assert useful_hold(cps, 1, 90, 90) == 90
    p0, _ = schedule(cps, now=0, off_s=35)
    assert (p0.holds, p0.delay_s) == (4, pytest.approx(115 + 3 * 35))
    stuck = [cps[0], replace(cps[1], lag_s=200)]               # nothing useful: floored at 15 s a hold
    assert schedule(stuck, now=0, off_s=35)[0].holds == math.ceil(205 / 15)
