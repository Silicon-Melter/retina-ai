"""Measured signal programs (E4) for a config's `signals:` block, written as a SUMO additional file.

Each site lists its lights (`tls`) and either a fixed `cycle_s` or `cycles_s`, the cycle lengths measured over the day
(s). A light keeps netconvert's phases and only its greens are stretched (yellow and all-red phases keep their length),
so a cycle lasts the measured time. A site with `cycles_s` has no fixed plan (manual control at DS-33 and PN-10): each
cycle's length is drawn from the list, from the run's seed, the same sequence for every light of the site, and the
program runs long enough for the whole run. The planner is not told: planner.costs still assumes ~90 s cycles.
"""
import random
from xml.sax.saxutils import quoteattr

PROGRAM = "real"
MIN_GREEN_S = 5.0


def is_green(state):
    """A phase stretched with the cycle: some link green and none yellow."""
    return "y" not in state.lower() and any(c in "Gg" for c in state)


def scaled(phases, cycle):
    """[(duration, state)] with the green phases stretched in proportion so the cycle lasts cycle s."""
    fixed = sum(d for d, s in phases if not is_green(s))
    green = sum(d for d, s in phases if is_green(s))
    k = max(cycle - fixed, MIN_GREEN_S * sum(map(is_green, (s for _, s in phases)))) / green
    return [(d * k if is_green(s) else d, s) for d, s in phases]


def draw(site, seed, horizon):
    """(cycle lengths s covering horizon s, offset s) of one site for one run."""
    rng = random.Random(f"{seed}:{site['tls'][0]}")
    pool = [site["cycle_s"]] if "cycle_s" in site else site["cycles_s"]
    out = []
    while sum(out) < horizon + max(pool):
        out.append(float(rng.choice(pool)))
    return out, rng.uniform(0, out[0])


def write(net, sites, seed, path, horizon):
    """Write the programs of every site to path; returns {site: cycle lengths used}."""
    lines, used = ["<additional>"], {}
    for name, site in sites.items():
        cycles, offset = draw(site, seed, horizon)
        used[name] = cycles
        for tls in site["tls"]:
            base = [(p.duration, p.state) for p in next(iter(net.getTLS(tls).getPrograms().values())).getPhases()]
            lines.append(f'  <tlLogic id={quoteattr(tls)} type="static" programID="{PROGRAM}" offset="{offset:.1f}">')
            for c in cycles:
                lines += [f'    <phase duration="{d:.1f}" state="{s}"/>' for d, s in scaled(base, c)]
            lines.append("  </tlLogic>")
    lines.append("</additional>")
    path.write_text("\n".join(lines) + "\n")
    return used


def extra_args(cfg, net, seed, path, horizon):
    """SUMO arguments of a config: its measured programs (written to path) if it has `signals`, then its `sumo_args`."""
    args = []
    if cfg.get("signals"):
        write(net, cfg["signals"], seed, path, horizon)
        args = ["-a", str(path)]
    return args + list(cfg.get("sumo_args", []))
