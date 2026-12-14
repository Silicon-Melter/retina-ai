"""Signal controllers for the ambulance runs: none (fixed programs), naive preemption, planner_fixed."""
from dataclasses import replace

import traci

from planner.schedule import CHAIN_KW, chained, schedule
from planner.signals import serve_state, transition
from planner.state import from_traci

MIN_GREEN = 5.0  # a running green is never cut before this many seconds
RELEASE_S = 30.0  # a serving CP gives its green back if the re-plan won't need it for this long; after a release
                  # it waits this long before serving again (the cross street's turn)
MAX_HOLD_S = 90.0  # a hold ends after this long even if the queue hasn't cleared (exit blocked); = schedule hold_cap


class Driver:
    """Overrides one traffic light: plays transition steps, then holds a state or resumes the program."""

    def __init__(self, tls):
        self.tls = tls
        self.program = traci.trafficlight.getProgram(tls)
        logic = traci.trafficlight.getAllProgramLogics(tls)[0]
        self.phases = [p.state for p in logic.phases]
        self.yellow = next(p.duration for p in logic.phases if "y" in p.state)
        self.steps, self.until, self.resume_phase = [], 0.0, None

    def go(self, tgt, t, resume_phase=None):
        """Move to state tgt safely; with resume_phase, hand back to the program at that phase afterwards."""
        cur = traci.trafficlight.getRedYellowGreenState(self.tls)
        start = t
        if traci.trafficlight.getProgram(self.tls) == self.program:  # still on the program: respect min green
            spent = traci.trafficlight.getPhaseDuration(self.tls) - (traci.trafficlight.getNextSwitch(self.tls) - t)
            if any(c in "Gg" and n not in "Gg" for c, n in zip(cur, tgt)):
                start = t + max(0.0, MIN_GREEN - spent)
        # a link already yellow is treated as green, so it gets a full yellow and the all-red again
        self.steps = transition(cur.replace("y", "G"), tgt, self.yellow)
        self.until, self.resume_phase = start, resume_phase

    def step(self, t):
        while self.steps and t >= self.until:
            state, dur = self.steps.pop(0)
            if not self.steps and self.resume_phase is not None:
                traci.trafficlight.setProgram(self.tls, self.program)
                traci.trafficlight.setPhase(self.tls, self.resume_phase)
                self.resume_phase = None
            else:
                traci.trafficlight.setRedYellowGreenState(self.tls, state)
            self.until = t + dur

    def cross_phase(self, approach):
        """First program phase with the approach red and some other link green (0 if the light has none)."""
        return next((i for i, s in enumerate(self.phases)
                     if all(s[k] not in "Gg" for k in approach) and any(c in "Gg" for c in s)), 0)


class NoPreempt:
    def step(self, t, amb_pos):
        pass


class Preempt:
    """Shared serve/restore of each CP's lights; subclasses decide when a CP starts serving."""

    def __init__(self, cps, stop_m):
        self.cps, self.stop_m = cps, stop_m  # stop_m[i][j]: stop line of light j of CP i (m along the route)
        self.drivers = {light.tls: Driver(light.tls) for cp in cps for light in cp.lights}
        self.state = ["idle"] * len(cps)  # idle -> serving -> done
        self.log = []  # (t, cp, event)

    def serve(self, i, t):
        for light in self.cps[i].lights:
            d = self.drivers[light.tls]
            d.go(serve_state(len(d.phases[0]), light.approach), t)
        self.state[i] = "serving"
        self.log.append((t, i, "serve"))

    def restore(self, i, t, release=False):
        """Hand the CP's lights back to their programs: done, or (release) idle so it can serve again later."""
        for light in self.cps[i].lights:
            d = self.drivers[light.tls]
            k = d.cross_phase(light.approach)
            d.go(d.phases[k], t, resume_phase=k)
        self.state[i] = "idle" if release else "done"
        self.log.append((t, i, "release" if release else "restore"))

    def step(self, t, amb_pos):
        if amb_pos is not None:
            for i in range(len(self.cps)):
                if self.state[i] == "serving" and amb_pos > self.stop_m[i][-1]:
                    self.restore(i, t)
            self.decide(t, amb_pos)
        for d in self.drivers.values():
            d.step(t)

    def decide(self, t, amb_pos):
        raise NotImplementedError


class Naive(Preempt):
    """Each CP turns the ambulance's approach green once the ambulance is within x_m of it, until it has passed."""

    def __init__(self, cps, stop_m, x_m):
        super().__init__(cps, stop_m)
        self.x_m = x_m

    def decide(self, t, amb_pos):
        for i in range(len(self.cps)):
            if self.state[i] == "idle" and self.stop_m[i][0] - amb_pos <= self.x_m:
                self.serve(i, t)


class PlannerFixed(Preempt):
    """Clears the fixed route: every period_s it re-plans (planner.schedule) and starts each CP's approach green so
    that it is green by the scheduled green start (after the yellow and the 2 s all-red)."""

    def __init__(self, cps, stop_m, view, period_s=1.0, observe=None, skip=(), max_hold=None,
                 exit_model=False, chain=False, near_m=None):
        super().__init__(cps, stop_m)
        self.exit_model = exit_model  # also read the free space beyond each CP (planner.state.exit_state)
        self.chain = chain  # also read each link's room and start lag (planner.state.chain_state)
        self.chain_held = set()  # CP indices served early so that the CP before them can discharge
        self.near_m = near_m  # within this distance of a CP's stop line the green is the ambulance's until it has
                              # passed, as with Naive (None: a hold can end, and wait RELEASE_S, at any distance)
        self.view, self.period_s, self.next_t = view, period_s, 0.0
        self.observe = observe  # optional (cp index, CPIn, CP) -> CPIn: what the cameras would report
        self.skip = set(skip)  # CP indices never served (ablation)
        self.max_hold = max_hold or {}  # CP index -> its green budget (s) for the whole pass (trade-off sweep)
        self.used = {}  # CP index -> green seconds it has held so far
        self.switch_s = {i: max(self.drivers[light.tls].yellow for light in cp.lights) + 2.0
                         for i, cp in enumerate(cps)}
        self.plan, self.inputs = {}, {}  # latest CPPlan and CPIn per CP index
        self.green_since = {}  # CP index -> when its approach is green (serve time + switch time)
        self.released = {}  # CP index -> when it last gave its green back

    def left(self, i):
        """Green seconds CP i may still hold (no budget: unlimited)."""
        return self.max_hold[i] - self.used.get(i, 0.0) if i in self.max_hold else float("inf")

    def near(self, i, amb_pos):
        """The ambulance is within near_m of CP i's stop line (never for a CP with a green budget)."""
        return self.near_m is not None and i not in self.max_hold and self.stop_m[i][0] - amb_pos <= self.near_m

    def decide(self, t, amb_pos):
        if t < self.next_t:
            return
        self.next_t = t + self.period_s
        todo = [i for i in range(len(self.cps)) if self.state[i] != "done"]
        kw = {"exit_model": True} if self.exit_model else {}
        skw = {}  # schedule()'s chain options
        if self.chain:
            kw["chain"], skw = True, CHAIN_KW
        inputs = from_traci(self.view, amb_pos, todo, self.green_since, **kw)
        if self.observe:
            inputs = [self.observe(i, c, self.cps[i]) for i, c in zip(todo, inputs)]
        inputs = [replace(c, hold_cap=self.left(i)) if i in self.max_hold else c for i, c in zip(todo, inputs)]
        for k, i in enumerate(todo):
            if self.state[i] != "serving":
                continue
            # re-plan as if this CP's light were red: give the green back if it isn't needed within RELEASE_S,
            # or if it has been held MAX_HOLD_S or used up its green budget (its queue isn't leaving)
            p = schedule([replace(c, green_since=None) if j == k else c for j, c in enumerate(inputs)], t, **skw)[k]
            early = p.green_s - self.switch_s[i] > t + RELEASE_S
            if i in self.chain_held and k > 0 and self.state[todo[k - 1]] == "serving":
                early = False  # the CP before it is still discharging into this link
            if self.near(i, amb_pos):
                continue
            if early or t - self.green_since[i] >= min(MAX_HOLD_S, self.left(i)):
                self.restore(i, t, release=True)
                self.released[i] = t
                self.used[i] = self.used.get(i, 0.0) + max(0.0, t - self.green_since.pop(i))
                inputs[k] = replace(inputs[k], green_since=None)
        for k, (i, c, p) in enumerate(zip(todo, inputs, schedule(inputs, t, **skw))):
            self.inputs[i], self.plan[i] = c, p
            if self.state[i] == "idle" and i not in self.skip and self.left(i) > 0 and (
                    self.near(i, amb_pos) or (p.green_s - self.switch_s[i] <= t
                                              and t >= self.released.get(i, -RELEASE_S) + RELEASE_S)):
                self.serve(i, t)
                self.green_since[i] = t + self.switch_s[i]
                if k > 0 and chained(inputs, k - 1):
                    self.chain_held.add(i)
                self.log[-1] += (round(p.arrive_s, 1), round(p.green_s, 1))
