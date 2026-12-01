"""Assembly as many small decisions: for each read line, which nearby line continues it (or END)?
Candidates for line i (box b): the next 3 lines in b, and the first lines of the boxes nearest to b on the page
(left of it or below it - the next column block in a vertical right-to-left layout), at most K. Chains of chosen
successors (each line used once) give the page order.
  labels(page): successor of each line from a reference grouping (Claude's assembly step)
  decode(n, choose): order from per-line choices"""
import json


def boxes_of(B):
    bx = []
    for i, b in enumerate(B):
        if not bx or bx[-1][0] != b:
            bx.append((b, []))
        bx[-1][1].append(i)
    return bx


def candidates(i, B, K=8):
    bx = boxes_of(B); where = {j: k for k, (_, ids) in enumerate(bx) for j in ids}
    k = where[i]; ids = bx[k][1]; pos = ids.index(i)
    c = ids[pos + 1:pos + 4]
    x, y, w, h = map(float, bx[k][0].split(','))

    def dist(o):
        ox, oy, ow, oh = map(float, bx[o][0].split(','))
        left = max(0.0, x - (ox + ow)); below = max(0.0, oy - (y + h))
        return (left + below) + 0.2 * (abs(oy - y) + abs((ox + ow) - x))
    others = sorted((o for o in range(len(bx)) if o != k), key=dist)[:K]
    for o in others:
        c.append(bx[o][1][0])
        if len(bx[o][1]) > 1:
            c.append(bx[o][1][1])
    seen = []
    for j in c:
        if j != i and j not in seen:
            seen.append(j)
    return seen[:K + 3]


def labels(order_groups, n):
    succ = {i: None for i in range(n)}
    for g in order_groups:
        for a, b in zip(g, g[1:]):
            succ[a] = b
    return succ


def decode(n, choose):
    """choose(i) -> successor id or None. Each line gets at most one predecessor (first come); chains in order of
    their first line."""
    succ, taken = {}, set()
    for i in range(n):
        s = choose(i)
        if s is not None and s not in taken and s != i:
            succ[i] = s; taken.add(s)
    order, used = [], set()
    for i in range(n):
        if i in taken or i in used:
            continue
        j = i
        while j is not None and j not in used:
            used.add(j); order.append(j); j = succ.get(j)
    return order + [i for i in range(n) if i not in used]
