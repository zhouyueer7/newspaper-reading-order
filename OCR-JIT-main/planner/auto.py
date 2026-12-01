"""Knob-free planner with an accuracy guarantee.

For each candidate configuration (which option per stratum, which check threshold), on the PROFILE sample:
  loss(c)  = metric(teacher run 1) - metric(c)            (paired, per item)
  loss(T2) = metric(teacher run 1) - metric(teacher run 2) (what re-running the teacher costs you)
Accept c if the 95% upper bootstrap bound of loss(c) <= the 95% upper bound of loss(T2): with 95% confidence it is
no worse than asking the teacher again. Among accepted configurations pick the cheapest. No threshold, margin or
trade-off is set by hand; check thresholds are just part of the configuration space.

Items are dicts of per-item stats; metric(items, choice) is supplied per application (micro F1, accuracy, CER).
"""
import random


def ucb(values_fn, n, B=2000, q=0.95, seed=0):
    rng = random.Random(seed)
    xs = sorted(values_fn([rng.randrange(n) for _ in range(n)]) for _ in range(B))
    return xs[int(q * B) - 1]


def choose(n, metric, configs, cost, teacher='T1', rerun='T2', B=2000):
    """configs: name -> per-item choice function (index -> option label); metric(idx, choice) -> quality (higher
    better) over the resampled item indices; cost(choice) -> mean cost (x teacher)."""
    T1 = lambda i: teacher
    bar = ucb(lambda idx: metric(idx, T1) - metric(idx, lambda i: rerun), n, B)
    rows = []
    for name, ch in configs.items():
        u = ucb(lambda idx: metric(idx, T1) - metric(idx, ch), n, B)
        always = all(ch(i) == teacher for i in range(n))          # keeping the teacher is always allowed
        rows.append((name, cost(ch), metric(list(range(n)), ch), u, always or u <= max(bar, 0.0)))
    ok = [r for r in rows if r[4]]
    best = min(ok, key=lambda r: (r[1], -r[2])) if ok else None
    return best, bar, rows
