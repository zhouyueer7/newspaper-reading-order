"""Automatic compilation planner.

A *profile* is a list of strata (job x kind of content), each with candidate options. For every option we know, on
the profile sample: cost per unit ($), error (letter/character error, lower is better) and units measured. The
planner chooses one option per stratum.

  plan_floor(profile, ref, delta)  - cheapest option whose error <= error(ref) + delta  (ref = the teacher; with no
                                     ground truth, error is measured against the teacher and its own self-disagreement
                                     is the bar: pass floor=... per stratum)
  plan_budget(profile, budget)      - minimise total error s.t. total cost <= budget (multiple-choice knapsack, DP)
  frontier(profile)                 - all budget-optimal plans (the cost-quality curve)

Strata are weighted by their share of the work (units x average length), so a plan's predicted error/cost is the
weighted mean over strata. Everything is pure Python; inputs are plain dicts so any collection can use it.
"""
from dataclasses import dataclass, field


@dataclass
class Option:
    name: str
    cost: float          # $ per unit
    error: float         # error on the profile sample (vs ground truth, or vs the teacher)
    n: int = 0           # units measured


@dataclass
class Stratum:
    name: str
    weight: float                          # share of the collection's work (e.g. characters)
    options: dict = field(default_factory=dict)
    floor: float = None                    # teacher self-disagreement, when judged without ground truth


def plan_floor(strata, ref, delta=0.0, min_n=1):
    plan = {}
    for s in strata:
        bar = (s.floor if s.floor is not None else s.options[ref].error) + delta
        ok = [o for o in s.options.values() if o.n >= min_n and o.error <= bar]
        plan[s.name] = min(ok, key=lambda o: (o.cost, o.error)).name if ok else ref
    return plan


def predict(strata, plan):
    W = sum(s.weight for s in strata)
    cost = sum(s.weight * s.options[plan[s.name]].cost for s in strata) / W
    err = sum(s.weight * s.options[plan[s.name]].error for s in strata) / W
    return cost, err


def plan_budget(strata, budget, bins=2000):
    """Exact up to cost discretisation: DP over strata, state = cost spent (weighted, in bins)."""
    W = sum(s.weight for s in strata)
    cmax = sum(s.weight * max(o.cost for o in s.options.values()) for s in strata) / W or 1.0
    unit = cmax / bins
    INF = float('inf')
    best = {0: (0.0, {})}                      # cost bin -> (weighted error, plan)
    for s in strata:
        nxt = {}
        for cb, (e, p) in best.items():
            for o in s.options.values():
                c2 = cb + round(s.weight * o.cost / W / unit)
                if c2 * unit > budget + 1e-12:
                    continue
                e2 = e + s.weight * o.error / W
                if e2 < nxt.get(c2, (INF,))[0]:
                    nxt[c2] = (e2, {**p, s.name: o.name})
        best = nxt
    if not best:
        return None
    return min(best.values(), key=lambda t: t[0])[1]


def frontier(strata, steps=40):
    W = sum(s.weight for s in strata)
    cmax = sum(s.weight * max(o.cost for o in s.options.values()) for s in strata) / W
    seen, out = set(), []
    for k in range(steps + 1):
        p = plan_budget(strata, cmax * k / steps)
        if p and tuple(sorted(p.items())) not in seen:
            seen.add(tuple(sorted(p.items())))
            out.append(p)
    return out
