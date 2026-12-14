"""Scheduler: green start per control point (CP) so the ambulance's queue has drained on arrival."""
import math
from dataclasses import dataclass


@dataclass
class CPIn:
    tt_s: float       # free travel time to this CP's stop line from the previous CP's (CP 0: from the ambulance)
    queue_veh: float  # vehicles that must clear this CP ahead of the ambulance
    free_veh: float   # free storage on the link before this CP (unused for CP 0)
    sat_vps: float    # discharge rate at this CP's stop line when green, veh/s (> 0)
    green_since: float | None = None  # set once the approach is already green (a re-plan keeps that start)
    hold_cap: float | None = None     # this CP's cap on the green lead (None: schedule()'s hold_cap)
    exit_free: float = math.inf       # vehicles of free space beyond this CP (inf: the exit never blocks)
    exit_rate: float = math.inf       # veh/s at which that space drains
    room_veh: float | None = None     # chain model: vehicles the link before this CP still takes before its fullest
                                      # lane blocks the entry (None: chain model off for this CP)
    lag_s: float = 0.0                # chain model: s from this CP's green until the tail of that link's queue moves


@dataclass
class CPPlan:
    arrive_s: float   # predicted ambulance arrival at the stop line
    green_s: float    # approach green start
    delay_s: float    # delay added at this CP (queue can't clear in time); carries to later CPs
    capped: bool      # the clear time exceeded hold_cap
    holds: int = 1    # holds the queue needs (chain model; > 1: the green is given back in between)


def clear_time(c: CPIn, startup: float = 2.0, margin: float = 3.0) -> float:
    """Seconds from green until the queue ahead of the ambulance has left: the part that fits in the free space beyond
    the CP leaves at sat_vps, the rest only as fast as that space drains."""
    fit = min(c.queue_veh, c.exit_free)
    rest = c.queue_veh - fit
    return startup + fit / c.sat_vps + (rest / min(c.sat_vps, c.exit_rate) if rest > 0 else 0.0) + margin


OFF_S = 35.0         # chain model: the controller's RELEASE_S plus the switch back to green (yellow + all-red)
MIN_USEFUL_S = 15.0  # chain model: floor on the useful part of a hold, so the number of holds stays bounded
NEAR_M = 150.0       # chain model: within this distance of a stop line the controller keeps the green (as Naive)
NEAR_S = 40.0        # ... so the last NEAR_M of queue (20 vehicles a lane at 0.5 veh/s) never waits for a new hold
CHAIN_KW = {"off_s": OFF_S, "near_s": NEAR_S}  # schedule()'s options with the chain model


def chained(cps: list[CPIn], i: int) -> bool:
    """CP i's queue does not fit in the room of the link to CP i+1 (chain model on at CP i+1)."""
    return i + 1 < len(cps) and cps[i + 1].room_veh is not None and cps[i].queue_veh > cps[i + 1].room_veh


def useful_hold(cps: list[CPIn], i: int, cap: float, hold_cap: float) -> float:
    """Seconds of one hold in which CP i's queue can leave. Chained to CP i+1, it only leaves while that light is
    green too, and that hold must also cover its own start lag and the ambulance's way to it."""
    if not chained(cps, i):
        return cap
    nxt = cps[i + 1]
    nxt_cap = hold_cap if nxt.hold_cap is None else nxt.hold_cap
    return min(cap, nxt_cap - nxt.lag_s - nxt.tt_s + nxt.room_veh / cps[i].sat_vps)


def schedule(cps: list[CPIn], now: float, startup: float = 2.0, margin: float = 3.0,
             hold_cap: float = 90.0, off_s: float = 0.0, near_s: float = 0.0) -> list[CPPlan]:
    """One forward pass over the CPs: green start, predicted arrival and delay for each. off_s (chain model): a hold
    that reaches its cap is given back for this long before the light can be held again; 0 = one unbroken hold.
    near_s: the last seconds of a queue's discharge that need no new hold (the controller's near rule)."""
    if any(c.sat_vps <= 0 for c in cps):
        raise ValueError("sat_vps must be > 0")
    if any(c.exit_rate <= 0 for c in cps):
        raise ValueError("exit_rate must be > 0")
    out: list[CPPlan] = []
    t = now
    for i, c in enumerate(cps):
        t += c.tt_s                                # free arrival, incl. delays carried from earlier CPs
        clear = clear_time(c, startup, margin)
        if c.green_since is not None:              # already green: the queue left discharges from now
            t += max(0.0, now + clear - t)
            out.append(CPPlan(arrive_s=t, green_s=c.green_since, delay_s=0.0, capped=False))
            continue
        cap = hold_cap if c.hold_cap is None else c.hold_cap
        lead = min(clear, cap)                     # green starts at most cap before the free arrival
        need = t - lead
        late = max(0.0, now - need)                # a green can't start in the past
        delay = (clear - lead) + late
        green = need + late
        holds = 1
        if off_s:                                  # a hold that ends before the queue has left is off for off_s
            holds = max(1, math.ceil((clear - near_s) / max(useful_hold(cps, i, cap, hold_cap), MIN_USEFUL_S)))
            delay += (holds - 1) * off_s
        if i > 0 and c.room_veh is None:           # spillback: cars released at CP i-1 must not fill the link
            prev = out[i - 1]
            green = min(green, prev.green_s + c.tt_s + c.free_veh / cps[i - 1].sat_vps)
            green = max(green, now)
        elif i > 0 and chained(cps, i - 1):        # chain: this link's queue must be moving at its tail by the time
            prev = out[i - 1]                      # the cars released at CP i-1 have used up the room
            green = max(min(green, prev.green_s + c.room_veh / cps[i - 1].sat_vps - c.lag_s), now)
        t += delay
        out.append(CPPlan(arrive_s=t, green_s=green, delay_s=delay, capped=clear > cap, holds=holds))
    return out
