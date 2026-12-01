"""RL step 1 (CPU): reward of every option of every multiple-choice item = change in the page's block order (human GT,
contiguity2) when ONLY that one decision is applied on top of box order.
  option q (a candidate run): link k -> q (q's old predecessor loses it; box order fills the rest)
  option Z:                   k's article ends here (no box-order link k -> k+1)
Reward = fold block order (after) - fold block order (box order), per item and option, aligned with the MC prob list
(cands..., Z). Output: <MC>/reward_cv{cv}.json = [[item index, [r_0, ..., r_Z]], ...]
    cd OCR-JIT-main && .venv/bin/python ../analysis/geo_rl_reward.py runs/geo_mc_x runs/geo_out_x
"""
import json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_pairs as G   # noqa: E402,F401  (puts the kit's ecpo/ on sys.path)
import contiguity2 as C2   # noqa: E402

MC, OUTD = sys.argv[1], sys.argv[2]
all_items = {}
NP = int(os.environ.get('NP', '16'))
BASE = os.environ.get('BASE', 'box')     # 'claude': the other runs follow Claude's labels (item gold, within the options)
LET = 'ABCDEFGH'
REF = os.environ.get('REF', 'human')    # 'claude': score against Claude's own article groups instead of the human GT
OUTN = ('reward' if BASE == 'box' else f'reward_{BASE}') + ('' if REF == 'human' else f'_ref{REF}')
_CB = {}
if REF == 'claude':                      # Claude's groups (claude_groups_dev raw output) as the reference articles
    for _r in map(json.loads, open(os.path.join(G.KIT, 'data/newspaper/claude_groups_dev.jsonl'))):
        bl = []
        for _s, _p in _r['pages'].items():
            for g in json.loads(_p['raw'])['groups']:
                b = C2.EV.han(''.join(_p['lines'][i] for i in g))
                if len(b) >= 2:
                    bl.append(b)
        _CB[_r['fold']] = bl


def score_ref(fold, text):
    """contiguity2.score's block order, with Claude's groups as the reference blocks (same piece counting)."""
    blocks = _CB[fold]
    p = C2.EV.han(text); m = C2.EV.align(''.join(blocks), p); pos = 0
    rd = w = 0.0
    for b in blocks:
        rs = C2.runs_of([i for i in range(pos, pos + len(b)) if i in m], m)
        if sum(map(len, rs)) / len(b) >= 0.3:
            ch = C2.chain(rs, m); main = [rs[k] for k in sorted(ch)]
            pieces = 1 + sum(1 for a, c in zip(main, main[1:]) if m[c[0]] - m[a[-1]] > (c[0] - a[-1]) + 3 + (c[0] - a[-1]) // 2)
            pieces += sum(1 for k in range(len(rs)) if k not in ch and len(rs[k]) >= 10)
            rd += len(b); w += len(b) / pieces
        pos += len(b)
    return w / rd if rd else 0


def SCORE(fold, text):
    return C2.score(fold, text, 'block')['order_in_read'] if REF == 'human' else score_ref(fold, text)


def decode(R, lines, nxt0, ends):
    nxt, prv = dict(nxt0), {q: k for k, q in nxt0.items()}
    for k in range(len(R) - 1):
        q = k + 1
        if k in nxt or k in ends or q in prv:
            continue
        j = q
        while j in nxt:
            j = nxt[j]
        if j == k:
            continue
        nxt[k] = q; prv[q] = k
    order, used = [], set()
    for k in range(len(R)):
        if k in prv:
            continue
        j = k
        while j is not None and j not in used:
            used.add(j); order.append(j); j = nxt.get(j)
    order += [k for k in range(len(R)) if k not in used]
    return '\n'.join(lines[i] for k in order for i in R[k])


def fold_job(a):
    fold, pages, items = a                       # pages: [(pi, page)], items: [(idx, it)] on those pages
    nx0 = {pi: {} for pi, _ in pages}
    if BASE == 'claude':                         # Claude's deviation links (only when offered among the options)
        for _, it in all_items[fold]:
            g = it['gold']
            if g not in (None, 'Z') and it['cands'][LET.index(g)] != it['k'] + 1:
                nx0[it['page']][it['k']] = it['cands'][LET.index(g)]
        for pi in nx0:                           # keep one predecessor per run (first wins)
            seen, keep = set(), {}
            for k, q in sorted(nx0[pi].items()):
                if q not in seen:
                    seen.add(q); keep[k] = q
            nx0[pi] = keep
    base = {pi: decode(p['runs'], p['lines'], nx0[pi], set()) for pi, p in pages}
    pos = [pi for pi, _ in pages]

    def sc(pi, txt):
        return SCORE(fold, '\n'.join(txt if q == pi else base[q] for q in pos))
    b0 = SCORE(fold, '\n'.join(base[q] for q in pos))
    P = dict(pages); out = []
    for idx, it in items:
        if 'q' in it:                            # backward item (geo_mcb.py): option k = link k -> q, Z = q starts an article
            assert BASE == 'box'
            pg = P[it['page']]; q = it['q']; rs = []
            for k in it['cands']:
                rs.append(0.0 if k == q - 1 else sc(it['page'], decode(pg['runs'], pg['lines'], {k: q}, set())) - b0)
            rs.append(sc(it['page'], decode(pg['runs'], pg['lines'], {}, {q - 1})) - b0)
            out.append([idx, [round(r, 5) for r in rs]]); continue
        pg = P[it['page']]; k = it['k']; rs = []
        n0 = nx0[it['page']]
        for q in it['cands']:
            nx = {a: b for a, b in n0.items() if a != k and b != q}
            if q != k + 1:
                nx[k] = q
            elif k not in n0 and q not in n0.values():
                rs.append(0.0); continue
            rs.append(sc(it['page'], decode(pg['runs'], pg['lines'], nx, set())) - b0)
        nx = {a: b for a, b in n0.items() if a != k}
        rs.append(sc(it['page'], decode(pg['runs'], pg['lines'], nx, {k})) - b0)
        out.append([idx, [round(r, 5) for r in rs]])
    return out


if __name__ == '__main__':
    for cv in (0, 1):
        items = [json.loads(l) for l in open(os.path.join(MC, f'items_cv{cv}.jsonl'))]
        op = json.load(open(os.path.join(OUTD, f'open_P1_cv{cv}.json')))
        byf = {}
        for pi, p in enumerate(op):
            byf.setdefault(p['fold'], ([], []))[0].append((pi, p))
        f_of = {pi: p['fold'] for pi, p in enumerate(op)}
        for idx, it in enumerate(items):
            byf[f_of[it['page']]][1].append((idx, it))
        all_items = {f: its for f, (_, its) in byf.items()}
        jobs = []
        for f, (pages, its) in byf.items():           # split each fold's items into chunks for parallelism
            for c in range(0, len(its), 40):
                jobs.append((f, pages, its[c:c + 40]))
        with Pool(NP) as pool:
            res = sorted(r for o in pool.imap_unordered(fold_job, jobs) for r in o)
        json.dump(res, open(os.path.join(MC, f'{OUTN}_cv{cv}.json'), 'w'))
        # signal summary
        n = len(res)
        best_dev = sum(1 for _, r in res if max(r) > 1e-4)
        neg = [x for _, r in res for x in r if x < -1e-4]; pz = [x for _, r in res for x in r if x > 1e-4]
        print(f'cv{cv}: items {n} | items with a positive option {best_dev} ({best_dev / n:.2f}) | '
              f'positive rewards {len(pz)} mean {sum(pz) / max(1, len(pz)):.5f} | negative {len(neg)} mean {sum(neg) / max(1, len(neg)):.5f} | '
              f'Z positive {sum(r[-1] > 1e-4 for _, r in res)} Z negative {sum(r[-1] < -1e-4 for _, r in res)}', flush=True)
