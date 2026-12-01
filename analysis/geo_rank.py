"""Learned geometric candidate ranker + end-of-article classifier (CPU, LightGBM), trained on human-derived labels.

Runs come from an existing pairwise run (default P1's predicted runs on open_lines_dev, both halves). For every run k
the pool is: its own box + the 16 nearest boxes (no cap) + always run k+1 (box order's next). Label: the run that
starts with the human successor of k's last line (analysis/human_labels.py). Trained on one half, applied to the other.

Writes runs/geo_out/rank_cv{0,1}.json: per page {runs, cands: {k: [[q, score], ...] best first], end: {k: P(end)}}
and prints recall@K of the human successor, plus page block order of a geometry-only stitcher (top-1 if margin).
    cd OCR-JIT-main && .venv/bin/python ../analysis/geo_rank.py runs/geo_out [P1]
"""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_pairs as G, human_labels as H   # noqa: E402

OUTD = sys.argv[1]; SRC = sys.argv[2] if len(sys.argv) > 2 else 'P1'
POOL_BOXES = 16
PUNCT = set('。」』！？）；')


def pool_of(P, R, k):
    rb = [P.where[r[0]][0] for r in R]; me = G.box_xywh(P.bx[rb[k]][0])
    near = set(sorted(range(len(P.bx)), key=lambda b: (b != rb[k], G.edge_dist(me, G.box_xywh(P.bx[b][0]))))[:POOL_BOXES + 1])
    out = [q for q in range(len(R)) if q != k and rb[q] in near]
    if k + 1 < len(R) and k + 1 not in out:
        out.append(k + 1)
    return out


def run_feats(P, R, k):
    a = R[k][-1]; ka, pa = P.where[a]; n = len(P.L[a]); cap = P.cap[ka]
    s = R[k][0]; ks, ps = P.where[s]
    x, y, w, h = G.box_xywh(P.bx[ka][0]); W = max(1, P.X1 - P.X0); Hh = max(1, P.Y1 - P.Y0)
    nxt_fill = len(P.L[a + 1]) / cap if a + 1 < len(P.L) and P.B[a + 1] == P.B[a] else -1
    return [n / cap, n, cap, len(R[k]), pa == len(P.bx[ka][1]) - 1, len(P.bx[ka][1]), (x - P.X0) / W, (y - P.Y0) / Hh,
            w / W, h / Hh, P.L[a][-1:] in PUNCT, nxt_fill, ps == 0, len(P.L[s]) / P.cap[ks]]


def pair_feats(P, R, k, q, rank):
    a = R[k][-1]; b = R[q][0]; ka, pa = P.where[a]; kb, pb = P.where[b]
    W = max(1, P.X1 - P.X0); Hh = max(1, P.Y1 - P.Y0)
    ex, ey = P.col_xy(a); sx, sy = P.col_xy(b)
    A = G.box_xywh(P.bx[ka][0]); B = G.box_xywh(P.bx[kb][0])
    xo = max(0, min(A[0] + A[2], B[0] + B[2]) - max(A[0], B[0])) / max(1, min(A[2], B[2]))
    yo = max(0, min(A[1] + A[3], B[1] + B[3]) - max(A[1], B[1])) / max(1, min(A[3], B[3]))
    prv = b - 1; prv_fill = len(P.L[prv]) / P.cap[kb] if prv >= 0 and P.B[prv] == P.B[b] else -1
    colw_a = A[2] / max(1, len(P.bx[ka][1])); colw_b = B[2] / max(1, len(P.bx[kb][1]))
    return [ka == kb, pb - pa if ka == kb else 99, q == k + 1, q > k, q - k, (ex - sx) / W, (sy - ey) / Hh,
            (B[1] - A[1]) / Hh, (B[1] - (A[1] + A[3])) / Hh, (A[0] - (B[0] + B[2])) / W,
            G.edge_dist(A, B) / W, xo, yo, pb, pb == 0, len(P.bx[kb][1]), P.cap[kb], P.cap[kb] / max(1, P.cap[ka]),
            colw_b / max(1e-6, colw_a), B[2] / W, B[3] / Hh, len(P.L[b]) / P.cap[kb], len(P.L[b]), prv_fill,
            len(R[q]), rank]


def page_rows(pg):
    P = G.Page(pg['lines'], pg['boxes']); R = pg['runs']; first = {r[0]: k for k, r in enumerate(R)}
    hs, _ = H.human_succ(pg['fold'], P.L)
    out = []
    for k, r in enumerate(R):
        s = hs[r[-1]]; gold = first.get(s) if s is not None else None
        labelled = s is not None or any(H.key_of(pg['fold'], P.L[i]) is not None for i in r[-1:])
        pool = pool_of(P, R, k); rf = run_feats(P, R, k)
        ex, ey = P.col_xy(r[-1])

        def d(q):
            sx, sy = P.col_xy(R[q][0]); dx = ex - sx
            return (dx if dx > 0 else 2 * -dx) + 0.5 * abs(sy - ey)
        pool.sort(key=d)
        X = [rf + pair_feats(P, R, k, q, j) for j, q in enumerate(pool)]
        out.append({'k': k, 'pool': pool, 'X': X, 'gold': gold, 'end': s is None and labelled, 'labelled': labelled,
                    'rf': rf, 'midrun': s is not None and gold is None})
    return out


def load(cv):
    pages = json.load(open(os.path.join(OUTD, f'open_{SRC}_cv{cv}.json')))
    with Pool(32) as p:
        rows = p.map(page_rows, pages)
    return pages, rows


def fit(rows):
    X, y, grp, Xe, ye = [], [], [], [], []
    for pr in rows:
        for r in pr:
            if r['gold'] is not None and r['gold'] in r['pool']:
                X += r['X']; y += [int(q == r['gold']) for q in r['pool']]; grp.append(len(r['pool']))
            if r['labelled'] and not r['midrun']:
                Xe.append(r['rf']); ye.append(int(r['end']))
    rk = lgb.LGBMRanker(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20, verbose=-1)
    rk.fit(np.array(X, float), np.array(y), group=grp)
    ec = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1)
    ec.fit(np.array(Xe, float), np.array(ye))
    return rk, ec


if __name__ == '__main__':
    data = {cv: load(cv) for cv in (0, 1)}
    for cv in (0, 1):
        rk, ec = fit(data[1 - cv][1])
        pages, rows = data[cv]; ranks_old, ranks_new, out = [], [], []
        for pg, pr in zip(pages, rows):
            cands, end = {}, {}
            for r in pr:
                sc = rk.predict(np.array(r['X'], float)) if r['X'] else []
                order = sorted(zip(r['pool'], sc), key=lambda x: -x[1])
                cands[r['k']] = [[q, round(float(s), 4)] for q, s in order]
                end[r['k']] = round(float(ec.predict_proba(np.array([r['rf']], float))[0, 1]), 4)
                if r['gold'] is not None:
                    ranks_old.append(r['pool'].index(r['gold']) if r['gold'] in r['pool'] else 999)
                    newo = [q for q, _ in order]
                    ranks_new.append(newo.index(r['gold']) if r['gold'] in newo else 999)
            out.append({'fold': pg['fold'], 'page': pg['page'], 'runs': pg['runs'], 'cands': cands, 'end': end})
        json.dump(out, open(os.path.join(OUTD, f'rank_cv{cv}{H.SUF}.json'), 'w'))
        n = len(ranks_new)
        print(f'cv{cv} runs with a reachable human successor {n}:  ' + '  '.join(
            f'@{K} {sum(x < K for x in ranks_old) / n:.3f}->{sum(x < K for x in ranks_new) / n:.3f}' for K in (1, 2, 4, 8, 12, 16)))
        ye = [r['end'] for pr in rows for r in pr if r['labelled'] and not r['midrun']]
        pe = [e for o, pr in zip(out, rows) for r in pr if r['labelled'] and not r['midrun'] for e in [o['end'][r['k']]]]
        acc = sum((p >= 0.5) == y for p, y in zip(pe, ye)) / len(ye)
        print(f'cv{cv} end classifier acc {acc:.3f} (base rate end {sum(ye) / len(ye):.3f}, n {len(ye)})')
