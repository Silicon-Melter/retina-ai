"""Traffic-light signal strings: serve and safe transition states."""


def serve_state(n_links: int, approach: list[int]) -> str:
    """State with green on every approach link and red elsewhere."""
    if not approach or any(not 0 <= i < n_links for i in approach):
        raise ValueError(f"approach {approach} must be non-empty and within [0, {n_links})")
    return "".join("G" if i in approach else "r" for i in range(n_links))


def transition(cur: str, tgt: str, yellow: float, allred: float = 2.0) -> list[tuple[str, float]]:
    """Safe (state, duration_s) steps from cur to tgt; last is (tgt, 0.0) = hold."""
    if len(cur) != len(tgt):
        raise ValueError(f"state lengths differ: {len(cur)} vs {len(tgt)}")
    losing = [k for k, (c, t) in enumerate(zip(cur, tgt)) if c in "Gg" and t not in "Gg"]
    if not losing:
        return [(tgt, 0.0)]
    steps = [("".join("y" if k in losing else c for k, c in enumerate(cur)), yellow)]
    if allred:
        steps.append(("".join("r" if k in losing else c for k, c in enumerate(cur)), allred))
    return steps + [(tgt, 0.0)]
