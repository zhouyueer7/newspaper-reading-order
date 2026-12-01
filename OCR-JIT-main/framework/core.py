"""Owning the agent - task-agnostic core.

A task declares only:
    items(split)                    -> list of item ids            (splits: 'pool', 'profile', 'held')
    outputs(option, split)          -> {item id: output}           (cached runs; None if the option was never run)
    loss(item, output, split)       -> float in [0, 1]             (vs ground truth if the split has it, else vs the
                                                                    teacher's output: label-free agreement loss)
    cost(option, item)              -> $ (teacher API cost; open models count their GPU cost, ~0 here)
    stratum(item, split)            -> str (kind of content; '' if the task has one stratum)
    options                         -> list of option names; 'T1' / 'T2' are two teacher runs
    signals(option, split)          -> {item id: {name: value}}    (self-check signals usable for routing, e.g. agree)

Everything else is generic:
    certify_plan(task, ...)         - cheapest routing plan whose excess loss over the teacher is <= eps with
                                      probability >= 1 - delta (betting confidence bounds, Bonferroni over plans,
                                      eps = teacher re-run variability on a disjoint calibration half)
    evaluate(task, plan, split)     - quality and cost of a plan
Plans route each item by stratum and an optional signal threshold: {stratum: (option, signal, threshold)}; items
failing the threshold go to the teacher.
"""
import itertools, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'planner'))
import ltt  # noqa: E402


class Task:
    name = 'task'
    options = []
    def items(self, split): raise NotImplementedError
    def outputs(self, option, split): raise NotImplementedError
    def loss(self, item, output, split): raise NotImplementedError
    def cost(self, option, item): return 0.0
    def stratum(self, item, split): return ''
    def signals(self, option, split): return {}


def route(task, plan, split):
    """-> {item: option label actually used} for a plan {stratum: (option, signal or None, threshold)}."""
    out = {}
    sig_cache = {}
    for it in task.items(split):
        opt, sig, thr = plan.get(task.stratum(it, split), ('T1', None, None))
        if opt != 'T1' and sig is not None:
            if opt not in sig_cache:
                sig_cache[opt] = task.signals(opt, split)
            v = sig_cache[opt].get(it, {}).get(sig)
            if v is None or v < thr:
                opt = 'T1'
        out[it] = opt
    return out


def evaluate(task, plan, split):
    used = route(task, plan, split)
    cache = {}
    L = []
    for it, opt in used.items():
        if opt not in cache:
            cache[opt] = task.outputs(opt, split) or {}
        L.append(task.loss(it, cache[opt].get(it), split))
    c = sum(task.cost(o, it) for it, o in used.items()) / max(1e-12, sum(task.cost('T1', it) for it in used))
    return {'loss': sum(L) / len(L), 'cost': c, 'n': len(L)}


def candidate_plans(task, split, thresholds=(None,), max_plans=200):
    strata = sorted({task.stratum(it, split) for it in task.items(split)})
    per = [('T1', None, None)] + [(o, s, t) for o in task.options if o not in ('T1', 'T2')
                                  for (s, t) in thresholds]
    plans = []
    for combo in itertools.product(per, repeat=len(strata)):
        plans.append(dict(zip(strata, combo)))
        if len(plans) >= max_plans:
            break
    return plans


def certify_plan(task, split='profile', thresholds=(None,), delta=0.05, seed=0):
    its = task.items(split)
    outs = {o: task.outputs(o, split) or {} for o in task.options}
    plans = candidate_plans(task, split, thresholds)
    names = {f'p{k}': p for k, p in enumerate(plans)}
    items = [{'id': it} for it in its]
    routes = {n: route(task, p, split) for n, p in names.items()}
    loss = lambda rec, lab: task.loss(rec['id'], outs.get(lab, {}).get(rec['id']), split)
    cost = lambda rec, lab: task.cost(lab, rec['id'])
    configs = {n: (lambda rec, n=n: routes[n][rec['id']]) for n in names}
    best, eps, rows = ltt.certify(items, configs, loss, cost, delta=delta, seed=seed)
    return names[best], eps, rows, names
