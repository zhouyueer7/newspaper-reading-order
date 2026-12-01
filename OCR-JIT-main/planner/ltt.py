"""Certified substitution: choose the cheapest configuration whose expected excess loss over the teacher is at most
epsilon, with probability >= 1 - delta (finite-sample, distribution-free).

Setting. Items i = 1..n drawn i.i.d. from the deployment distribution. For configuration c (which open model / repair
handles which part of the work) and the teacher T, per-item losses l_c(i), l_T(i) in [0, 1]. Excess risk
R(c) = E[l_c - l_T]. We want  min cost(c)  s.t.  R(c) <= eps.

Test. For each c, H0_c: R(c) > eps. With paired differences d_i = l_c(i) - l_T(i) in [-1, 1], Hoeffding gives the
valid p-value  p_c = exp(-n * max(0, eps - mean(d))^2 / 2). Reject H0_c at level delta / K (Bonferroni over the K
candidate configurations). Every rejected c satisfies R(c) <= eps with family-wise probability >= 1 - delta
(learn-then-test, Angelopoulos et al. 2021). The teacher itself (d = 0) is always admissible. Pick the cheapest
certified configuration.

Epsilon without a knob. eps is the teacher's own run-to-run excess loss, estimated on a disjoint calibration split
(half of the profile set): eps = upper (1 - delta) Hoeffding bound of mean(l_T2 - l_T1) over that split, floored at 0.
The test then runs on the other half, so eps is independent of the tested data.
"""
import math, random


def hoeffding_p(d, eps):
    n = len(d)
    if n == 0:
        return 1.0
    m = sum(d) / n
    return 1.0 if m >= eps else math.exp(-n * (eps - m) ** 2 / 2)


def betting_ucb(x, delta=0.05, lo=-1.0, hi=1.0, grid=400):
    """Upper confidence bound on E[x] for x in [lo, hi] via the Waudby-Smith & Ramdas (2023) betting martingale
    (hedged capital, predictable plug-in bets). Valid at level delta; much tighter than Hoeffding for small variance."""
    n = len(x)
    if n == 0:
        return hi
    z = [(v - lo) / (hi - lo) for v in x]            # rescale to [0, 1]
    def rejected(m):                                 # H0: E[z] = m vs H1: E[z] < m; bet on z falling below m
        K, mu, s2 = 1.0, 0.5, 0.25
        for i, zi in enumerate(z, 1):
            lam = min(math.sqrt(2 * math.log(1 / delta) / (s2 * i * math.log(i + 1) + 1e-12)), 0.5 / max(1 - m, 1e-6))
            K *= 1 + lam * (m - zi)
            if K >= 1 / delta:
                return True
            mu = (mu * i + zi) / (i + 1); s2 = (s2 * i + (zi - mu) ** 2) / (i + 1)
        return False
    # the confidence set is {m : not rejected}; scan upward from the mean, UCB = first rejected m
    mean = sum(z) / n
    for k in range(1, grid + 1):
        m = mean + (1 - mean) * k / grid
        if rejected(m):
            return lo + (hi - lo) * m
    return hi


def eps_from_rerun(l1, l2, delta=0.05):
    """Upper bound on the teacher's re-run excess loss mean(l2 - l1) (differences in [-1, 1])."""
    n = len(l1)
    m = sum(b - a for a, b in zip(l1, l2)) / n
    return max(0.0, m + math.sqrt(2 * math.log(1 / delta) / n))


def certify(items, configs, loss, cost, teacher='T1', rerun='T2', delta=0.05, seed=0, bound='betting'):
    """items: list of per-item records; configs: name -> choice fn(item) -> option label; loss(item, label) in [0,1];
    cost(item, label) -> $; returns (chosen name, eps, table)."""
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    cal, test = [items[i] for i in idx[: len(idx) // 2]], [items[i] for i in idx[len(idx) // 2:]]
    if bound == 'betting':
        eps = max(0.0, betting_ucb([loss(it, rerun) - loss(it, teacher) for it in cal], delta))
    else:
        eps = eps_from_rerun([loss(it, teacher) for it in cal], [loss(it, rerun) for it in cal], delta)
    K = len(configs)
    rows = []
    for name, ch in configs.items():
        d = [loss(it, ch(it)) - loss(it, teacher) for it in test]
        if bound == 'betting':
            u = betting_ucb(d, delta / K)
            p = 0.0 if u <= eps else 1.0          # certified iff the (delta/K)-level UCB of excess loss <= eps
        else:
            p = hoeffding_p(d, eps)
        c = sum(cost(it, ch(it)) for it in items) / max(1e-12, sum(cost(it, teacher) for it in items))
        teacher_only = all(ch(it) == teacher for it in items)
        rows.append(dict(name=name, mean_excess=sum(d) / len(d), p=p, certified=teacher_only or p <= delta / K, cost=c))
    ok = [r for r in rows if r['certified']]
    best = min(ok, key=lambda r: (r['cost'], r['mean_excess']))
    return best['name'], eps, rows
