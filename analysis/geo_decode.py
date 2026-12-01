"""CPU step for the pairwise stitcher: decision accuracy (vs Claude) and page decoding + block order (vs human GT).

Decoding of one page: runs come from the boundary step (P >= 0.5, done in geo_infer). Successor joins are accepted
greedily from the most to the least confident while P >= t, each run getting at most one successor and one
predecessor and no cycles; chains are then read in order of their first run. The 'end of article' threshold t is
chosen on the OTHER half (cross-tuning), so the reported score never sees its own tuning.
mode 'mutual' first keeps only mutual-best joins (k's best successor is q and q's best predecessor is k).

    cd OCR-JIT-main && .venv/bin/python ../analysis/geo_decode.py runs/geo_out P0 P1 P2 P3 [K0]
"""
import json, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import geo_pairs as G   # noqa: E402
sys.path.insert(0, os.path.join(G.KIT, 'dsl')); sys.path.insert(0, G.KIT)
import contiguity2 as C2   # noqa: E402

GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)     # 1.01 = no successor joins (= box order, sanity check)
OUT = sys.argv[1] if len(sys.argv) > 1 else None


def mutual(edges):
    """Keep k->q only if q is k's best successor AND k is q's best predecessor (precision over recall)."""
    bs, bp = {}, {}
    for k, q, p in edges:
        if p > bs.get(k, (None, -1))[1]:
            bs[k] = (q, p)
        if p > bp.get(q, (None, -1))[1]:
            bp[q] = (k, p)
    return [[k, q, p] for k, (q, p) in bs.items() if bp[q][0] == k]


DEFAULTS = os.environ.get('DEFAULTS', '1') == '1'   # 2026-11-05 fix: pulled runs keep their box-order tail


def decode(page, t, mode='greedy'):
    R = page['runs']; nxt, prv = links(page, t, mode)
    order, used = [], set()
    for k in range(len(R)):
        if k in prv:
            continue
        j = k
        while j is not None and j not in used:
            used.add(j); order.append(j); j = nxt.get(j)
    order += [k for k in range(len(R)) if k not in used]
    return '\n'.join(page['lines'][i] for k in order for i in R[k])


def links(page, t, mode='greedy'):
    """the chosen links of a page: (next run of k, previous run of q), greedy by probability, then box-order fallback"""
    R = page['runs']; nxt, prv = {}, {}
    edges = mutual(page['successor']) if mode == 'mutual' else page['successor']
    for k, q, p in sorted(edges, key=lambda x: -x[2]):
        if p < t:
            break
        if k in nxt or q in prv:
            continue
        j = q                                   # cycle check: does q's chain lead back to k?
        while j in nxt:
            j = nxt[j]
        if j == k:
            continue
        nxt[k] = q; prv[q] = k
    if DEFAULTS:                                # box order as fallback edges k -> k+1 where nothing else was chosen
        for k in range(len(R) - 1):
            q = k + 1
            if k in nxt or q in prv:
                continue
            j = q
            while j in nxt:
                j = nxt[j]
            if j == k:
                continue
            nxt[k] = q; prv[q] = k
    return nxt, prv


def texts(pages, t, mode='greedy'):
    by = {}
    for p in pages:
        by.setdefault(p['fold'], []).append(decode(p, t, mode))
    return [(f, '\n'.join(v)) for f, v in by.items()]


def score_job(args):
    v, cv, t, mode = args
    pages = json.load(open(os.path.join(OUT, f'open_{v}_cv{cv}.json')))
    return (v, mode), cv, t, C2.summary(texts(pages, t, mode), 'block')


def k0_job(args):
    _, cv = args
    rows = [(j['fold'], j['text']) for j in map(json.loads, open(os.path.join(OUT, f'pred_K0_cv{cv}.jsonl')))]
    return 'K0', cv, None, C2.summary(rows, 'block')


def decisions(v, cv):
    T = json.load(open(os.path.join(OUT, f'teacher_{v}_cv{cv}.json')))
    b = [(p >= 0.5) == y for pg in T for _, p, y in pg['boundary']]
    top = hit = end_ok = ends = 0
    for pg in T:
        by = {}
        for k, q, p, y, end in pg['successor']:
            by.setdefault(k, []).append((p, y, end))
        for k, c in by.items():
            if c[0][2]:                        # article really ends here
                ends += 1; end_ok += max(p for p, _, _ in c) < 0.5
            elif any(y for _, y, _ in c):
                top += 1; hit += max(c)[1]
    return {'boundary_acc': round(sum(b) / max(1, len(b)), 3), 'succ_top1': round(hit / max(1, top), 3),
            'end_recall@0.5': round(end_ok / max(1, ends), 3), 'n': [len(b), top, ends]}


if __name__ == '__main__':
    vs = [v for v in sys.argv[2:] if v != 'K0']
    have = [(v, cv) for v in vs for cv in (0, 1) if os.path.exists(os.path.join(OUT, f'open_{v}_cv{cv}.json'))]
    jobs = [(v, cv, t, m) for v, cv in have for t in GRID for m in ('greedy', 'mutual')]
    k0 = [('K0', cv) for cv in (0, 1) if 'K0' in sys.argv[2:] and os.path.exists(os.path.join(OUT, f'pred_K0_cv{cv}.jsonl'))]
    with Pool(min(40, len(jobs) + len(k0) or 1)) as pool:
        res = pool.map(score_job, jobs) + pool.map(k0_job, k0)
    S = {(v, cv, t): s for v, cv, t, s in res}
    for (v0, cv) in have:
      print(f'{v0} cv{cv} | decisions vs Claude {decisions(v0, cv)}')
      for m in ('greedy', 'mutual'):
        v = (v0, m); other = 1 - cv
        if all((v, other, t) in S for t in GRID):
            t_star = max(GRID, key=lambda t: S[(v, other, t)]['order_in_read'])
        else:
            t_star = 0.5
        print(f'   {m:6s} block order: t=0.5 {S[(v, cv, 0.5)]["order_in_read"]:.3f} | cross-tuned t*={t_star}: '
              f'{S[(v, cv, t_star)]["order_in_read"]:.3f} (cov {S[(v, cv, t_star)]["coverage"]:.3f})')
        print('          grid', {t: S[(v, cv, t)]['order_in_read'] for t in GRID})
    for _, cv in k0:
        print(f'K0 cv{cv} | kit runs_stitch | {S[("K0", cv, None)]}')
