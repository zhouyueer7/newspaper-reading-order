"""Human-derived successor labels (instead of Claude's) for any OCR lines of a dev fold.

Each line goes to the human block it shares most 3-grams with, at the median position of its 3-grams inside that
block (the kit's ecpo/oracle_lines.py method). Within a page, the successor of a line is the next line of the same
block by position; lines with < 3 Han chars or no match get no label (successor None, and nothing points to them).

    cd OCR-JIT-main && .venv/bin/python ../analysis/human_labels.py
prints (1) label coverage on open_lines_dev, (2) block order of perfect decisions with these labels through the
pairwise pipeline (runs, capped candidates, decoder) on the REAL input, (3) agreement with Claude on Claude's lines.
"""
import json, os, statistics as st, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import geo_pairs as G   # noqa: E402
sys.path.insert(0, os.path.join(G.KIT, 'dsl'))
import eval_ecpo as EV, churroir as CI, contiguity2 as C2   # noqa: E402
from stitch import page_lines   # noqa: E402

_BLOCKS = {}
LABELS = os.environ.get('LABELS', 'human')      # 'claude': Claude's dev groupings (claude_groups_dev) as the blocks
# 'claude_own': the input pages ARE Claude's own dev lines (geo_infer INPUT=claude): Claude's successors, no transfer
SUF = {'human': '', 'claude': '_cl', 'claude_own': '_co'}[LABELS]
_OWN = None


def own_succ(fold, L):
    global _OWN
    if _OWN is None:
        _OWN = {(f, tuple(P.L)): succ for f, _, P, succ in G.teacher_pages()}
    return _OWN[(fold, tuple(L))]
_CL = None
# TRANSFER=align: simplified characters on both sides, every occurrence of every 2-gram votes for the line's start
# offset in the block, and within a page each block position is used by at most one line (ambiguous lines go last).
# Default '3gram' = the kit's method (first occurrence of every other 3-gram, median).
TRANSFER = os.environ.get('TRANSFER', '3gram')
_T2S, _CC = {}, None


def norm(h):
    global _CC
    if TRANSFER != 'align':
        return h
    if _CC is None:
        import opencc
        _CC = opencc.OpenCC('t2s')
    out = []
    for c in h:
        if c not in _T2S:
            _T2S[c] = _CC.convert(c)[:1] or c
        out.append(_T2S[c])
    return ''.join(out)


def claude_blocks(fold):
    global _CL
    if _CL is None:
        _CL = {}
        for j in map(json.loads, open(os.path.join(G.KIT, 'data/newspaper/claude_groups_dev.jsonl'))):
            bl = []
            for sid, p in sorted(j['pages'].items()):
                for grp in G.groups_of(p['raw'], len(p['lines'])):
                    b = EV.han(''.join(p['lines'][i] for i in grp))
                    if len(b) >= 2:
                        bl.append(b)
            _CL[j['fold']] = bl
    return _CL.get(fold, [])


def blocks_of(fold):
    if fold not in _BLOCKS:
        if LABELS == 'claude':
            bl = claude_blocks(fold)
        else:
            gt = CI.parse(open(os.path.join(EV.GT_DIR, fold + '.cir'), encoding='utf-8').read())
            bl = C2.segments(gt, 'block')
        bl = [norm(b) for b in bl]
        _BLOCKS[fold] = (bl, [{b[i:i + 3] for i in range(len(b) - 2)} for b in bl])
        if TRANSFER == 'align':                      # 2-gram -> all positions, per block
            idx = []
            for b in bl:
                d = {}
                for i in range(len(b) - 1):
                    d.setdefault(b[i:i + 2], []).append(i)
                idx.append(d)
            _IDX[fold] = idx
    return _BLOCKS[fold]


_IDX = {}


def block_of(fold, h):
    bl, bg = blocks_of(fold)
    if len(h) < 3:
        return None
    g = {h[i:i + 3] for i in range(len(h) - 2)}; sc = [len(g & x) for x in bg]
    if not sc or max(sc) == 0:
        return None
    return max(range(len(sc)), key=sc.__getitem__)


def starts(fold, b, h):
    """Candidate start offsets of line h in block b, best first: [(score, start)]."""
    c = {}
    for i in range(len(h) - 1):
        for p in _IDX[fold][b].get(h[i:i + 2], ()):
            c[p - i] = c.get(p - i, 0) + 1
    sm = {s: v + 0.5 * (c.get(s - 1, 0) + c.get(s + 1, 0)) for s, v in c.items()}   # tolerate one insertion/deletion
    return sorted(((v, s) for s, v in sm.items()), key=lambda x: (-x[0], x[1]))


def key_of(fold, line):
    """(block, position) or None (page-independent; TRANSFER=align refines positions per page in human_succ)."""
    if LABELS == 'claude_own':                   # every one of Claude's own lines carries Claude's label
        return (0, 0)
    bl, bg = blocks_of(fold); h = norm(EV.han(line))
    b = block_of(fold, h)
    if b is None:
        return None
    if TRANSFER == 'align':
        c = starts(fold, b, h)
        return (b, c[0][1] if c else 0)
    hits = [x for x in (bl[b].find(h[i:i + 3]) for i in range(0, len(h) - 2, 2)) if x >= 0]
    return (b, st.median(hits) if hits else 0)


def align_keys(fold, L):
    H = [norm(EV.han(l)) for l in L]; keys = [None] * len(L); todo = []
    for i, h in enumerate(H):
        b = block_of(fold, h)
        if b is None:
            continue
        c = starts(fold, b, h)
        if not c:
            keys[i] = (b, 0); continue
        rival = max((v for v, s in c if abs(s - c[0][1]) >= max(2, len(h) // 2)), default=0)
        todo.append((-(c[0][0] - rival), -len(h), i, b, c))
    used = {}
    for _, _, i, b, c in sorted(todo):              # confident lines first
        n = len(H[i]); u = used.setdefault(b, set()); pick = c[0][1]
        for v, s in c:
            if v < 0.5 * c[0][0]:
                break
            if sum(p in u for p in range(s, s + n)) < 0.5 * n:
                pick = s; break
        u.update(range(pick, pick + n)); keys[i] = (b, pick)
    return keys


def human_succ(fold, L):
    if LABELS == 'claude_own':
        succ = own_succ(fold, L)
        return {i: succ[i] for i in range(len(L))}, len(L)
    keys = align_keys(fold, L) if TRANSFER == 'align' else [key_of(fold, l) for l in L]
    by = {}
    for i, k in enumerate(keys):
        if k is not None:
            by.setdefault(k[0], []).append((k[1], i))
    succ = {i: None for i in range(len(L))}
    for b, xs in by.items():
        xs.sort()
        for (_, a), (_, c) in zip(xs, xs[1:]):
            succ[a] = c
    return succ, sum(k is not None for k in keys)


def open_pages():
    out = []
    for r in map(json.loads, open(os.path.join(G.KIT, 'data/newspaper/open_lines_dev.jsonl'))):
        for sid, ls in page_lines(r).items():
            out.append((r['fold'], sid, G.Page([t for _, t in ls], [b for b, _ in ls])))
    return out


def oracle_fold(args):
    fold, pages = args; res = []; cov = n = 0
    for sid, P in pages:
        succ, m = human_succ(fold, P.L); cov += m; n += len(P.L)
        R = G.runs_from(P, lambda i: succ[i] == i + 1); first = {r[0]: k for k, r in enumerate(R)}; J = []
        for k, r in enumerate(R):
            s = succ[r[-1]]
            if s is not None and s in first and first[s] in G.candidates(P, R, k):
                J.append([k, first[s], 1.0])
        res.append({'fold': fold, 'lines': P.L, 'runs': R, 'successor': J})
    return res, cov, n


def agree_fold(args):
    fold, pages = args; same = tot = 0
    for sid, P, csucc in pages:
        hs, _ = human_succ(fold, P.L)
        for i in range(len(P.L)):
            if hs[i] is not None or csucc[i] is not None:
                tot += 1; same += hs[i] == csucc[i]
    return same, tot


if __name__ == '__main__':
    import geo_decode as D   # noqa: E402
    byf = {}
    for f, sid, P in open_pages():
        byf.setdefault(f, []).append((sid, P))
    with Pool(22) as pool:
        out = pool.map(oracle_fold, list(byf.items()))
    pages = [p for r, _, _ in out for p in r]
    print('open_lines_dev lines with a human label: %.3f' % (sum(c for _, c, _ in out) / sum(n for _, _, n in out)))
    print('perfect human-label decisions, pairwise pipeline, open_lines_dev:', C2.summary(D.texts(pages, 0.5), 'block'))
    tb = {}
    for f, sid, P, succ in G.teacher_pages():
        tb.setdefault(f, []).append((sid, P, succ))
    with Pool(22) as pool:
        ag = pool.map(agree_fold, list(tb.items()))
    print('Claude vs human successor on Claude lines (lines where either has one): %.3f' % (sum(a for a, _ in ag) / sum(t for _, t in ag)))
