"""Page column-grid relation of a jump a -> b (2026-11-16, idea from another team: a third of real jumps go to "the next
column on the left, near its top"). No hand-written category: generic numbers that LightGBM can combine.
Columns are estimated from box geometry (geo_pairs.Page.col_xy; columns run right to left inside a box, a column's
height ~ box height * fill). For line a (k's last column) and line b (q's first column):
  nb      number of page columns (any box) strictly between a and b horizontally that overlap b's top vertically
  dxcol   (centre x of a - centre x of b) / column width of a   (+1 = next column to the left)
  dytop   (top of b - top of a's column) / height of a's column
  nabove  number of page columns above b (x-overlap with b's column, bottom above b's top)
  gapy    (top of b - bottom of a's text) / page height
Diagnostic (dev): distribution of Claude's deviation jumps over (side, nb), and how many are in our 8 options.
    cd OCR-JIT-main && LABELS=claude_own BACK=DIR:q9b python ../analysis/colgrid.py runs/geo_mc_vl runs/geo_out_x q9vlrlT _co
"""
import os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def cols_of(P):
    """[(cx, colw, top, bottom_full, bottom_text)] per line id."""
    if getattr(P, '_cols', None) is None:
        from geo_pairs import box_xywh
        out = []
        for i in range(len(P.L)):
            k, pos = P.where[i]; x, y, w, h = box_xywh(P.bx[k][0]); n = len(P.bx[k][1]); cw = w / max(1, n)
            fill = min(1.0, len(P.L[i]) / max(1, P.cap[k]))
            out.append((x + w * (1 - (pos + 0.5) / n), cw, y, y + h, y + h * fill))
        P._cols = out
    return P._cols


def grid_feats(P, a, b):
    C = cols_of(P); ax, aw, at, ab, aend = C[a]; bx, bw, bt, bb, _ = C[b]; Hh = max(1, P.Y1 - P.Y0)
    lo, hi = min(ax, bx), max(ax, bx); band = bt + 0.1 * (bb - bt)
    nb = sum(1 for j, (cx, cw, t, bot, _) in enumerate(C) if j not in (a, b) and lo + 0.3 * min(aw, bw) < cx < hi - 0.3 * min(aw, bw)
             and t <= band and bot >= bt)
    nabove = sum(1 for j, (cx, cw, t, bot, _) in enumerate(C) if j != b and abs(cx - bx) < 0.5 * (cw + bw) and bot <= bt + 0.02 * Hh)
    return [min(nb, 30), (ax - bx) / max(1e-6, aw), (bt - at) / max(1, ab - at), min(nabove, 30), (bt - aend) / Hh]


if __name__ == '__main__':
    import geo_edge2 as E
    from multiprocessing import Pool

    def jumps(pg):
        P = E.G.Page(pg['lines'], pg['boxes']); R = pg['runs']; first = {r[0]: k for k, r in enumerate(R)}
        hs, _ = E.H.human_succ(pg['fold'], P.L); out = []
        for k, r in enumerate(R):
            s = hs[r[-1]]
            if s is None or s not in first or first[s] == k + 1:
                continue
            q = first[s]; f = grid_feats(P, r[-1], R[q][0])
            out.append((k, q, f))
        return out

    for cv in (0, 1):
        op, rows = E.rows_of(cv)
        opts = {(r['page'], r['k'], r['q']) for r in rows}
        with Pool(16) as p:
            J = p.map(jumps, op)
        c, ci = Counter(), Counter()
        for pi, pj in enumerate(J):
            for k, q, f in pj:
                side = 'left' if f[1] > 0.5 else 'right' if f[1] < -0.5 else 'same-x'
                key = (side, min(int(f[0]), 3), 'top' if f[3] == 0 else 'below-sth')
                c[key] += 1; ci[key] += (pi, k, q) in opts
        n = sum(c.values()); print(f'== cv{cv}: Claude deviation jumps {n}, in our options {sum(ci.values())} ({sum(ci.values()) / n:.0%})')
        for key, v in c.most_common(14):
            print(f'   {key[0]:6s} cols-between {key[1]}{"+" if key[1] == 3 else " "} {key[2]:9s}: {v:4d} ({v / n:.0%}) in options {ci[key] / v:.0%}')
        # base rate among option rows: how often is a left-adjacent-top candidate the true one?
        P_ = {}
        tot, pos = Counter(), Counter()
        for r in rows:
            pg = op[r['page']]; P = P_.setdefault(r['page'], E.G.Page(pg['lines'], pg['boxes'])); R = pg['runs']
            f = grid_feats(P, R[r['k']][-1], R[r['q']][0])
            key = 'left-adj-top' if f[1] > 0.5 and f[0] == 0 and f[3] == 0 else 'other'
            tot[key] += 1; pos[key] += (r['y'] or 0)
        print('   option rows: ' + ' | '.join(f'{k}: {tot[k]} rows, Claude-true {pos[k] / max(1, tot[k]):.1%}' for k in tot), flush=True)
