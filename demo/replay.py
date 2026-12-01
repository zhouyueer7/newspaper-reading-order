"""CPU replay of our final system (test block order 0.663). No model is run: the saved outputs of the final system
are decoded and scored with the course kit's scorer, so this works on a laptop.

  python demo/replay.py                         # every test spread: box order / ours / Claude, and the means
  python demo/replay.py --fold jb_0129_1920-04-03_0002to0003 [--page 1]
                                                # our reading order of one spread, run by run, with every jump

Data (demo/data, copied from the cluster run that produced the reported number):
  pred_best.json   per test page, every candidate link k -> q with the final classifier probability, and the
                   decision threshold t (written by analysis/test_score.py PRED=..., see analysis/slurm/demo_pred.sh)
  test_pages.json  the test pages as the system sees them: OCR lines, their OCR boxes, and the runs from the cutter
Requires only Python 3 (the scorer is in OCR-JIT-main/ecpo). Human labels are used only by the scorer.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, '..', 'OCR-JIT-main')
for p in ('ecpo', 'dsl', ''):
    sys.path.insert(0, os.path.join(KIT, p))
import contiguity2 as C2   # noqa: E402  (course kit scorer)


def load():
    P = json.load(open(os.path.join(HERE, 'data', 'pred_best.json'), encoding='utf-8'))
    pages = json.load(open(os.path.join(HERE, 'data', 'test_pages.json'), encoding='utf-8'))
    return P, pages


def links(runs, edges, t):
    """Step 5 decoding: take links >= t greedily, best first (each run at most one successor and one predecessor,
    no cycles), then box order k -> k+1 wherever nothing else was chosen."""
    nxt, prv = {}, {}

    def add(k, q):
        if k in nxt or q in prv:
            return
        j = q
        while j in nxt:
            j = nxt[j]
        if j != k:
            nxt[k] = q; prv[q] = k
    for k, q, p in sorted(edges, key=lambda e: -e[2]):
        if p < t:
            break
        add(k, q)
    for k in range(len(runs) - 1):
        add(k, k + 1)
    return nxt, prv


def run_order(page, edges, t):
    runs = page['runs']; nxt, prv = links(runs, edges, t); order, used = [], set()
    for k in range(len(runs)):
        if k in prv:
            continue
        j = k
        while j is not None and j not in used:
            used.add(j); order.append(j); j = nxt.get(j)
    return order + [k for k in range(len(runs)) if k not in used]


def spread_text(pages, P, fold):
    """The system's output for one spread: its pages' lines in reading order (same as the scorer's input)."""
    out = []
    for i, pg in enumerate(pages):
        if pg['fold'] == fold:
            out.append('\n'.join(pg['lines'][j] for k in run_order(pg, P['edges'][i], P['t']) for j in pg['runs'][k]))
    return '\n'.join(out)


def scores(P, pages):
    claude = {r['fold']: r['text'] for r in map(json.loads, open(os.path.join(KIT, 'data/newspaper/baselines/claude_groups_test.jsonl'), encoding='utf-8'))}
    folds = sorted({pg['fold'] for pg in pages})
    s = lambda f, x: C2.score(f, x, 'block')['order_in_read']          # noqa: E731
    box_pages = {'edges': [[] for _ in pages], 't': 2.0}
    rows = []
    for f in folds:
        ours = spread_text(pages, P, f)
        assert ours == P['ours'][f], 'decoding differs from the saved system output'
        rows.append((f, s(f, spread_text(pages, box_pages, f)), s(f, ours), s(f, claude[f])))
    print(f"{'test spread':34s} {'box order':>9s} {'ours':>7s} {'Claude':>7s}")
    for f, b, o, c in rows:
        print(f'{f:34s} {b:9.3f} {o:7.3f} {c:7.3f}')
    n = len(rows); m = [sum(r[i] for r in rows) / n for i in (1, 2, 3)]
    print(f"{'mean over ' + str(n) + ' spreads':34s} {m[0]:9.3f} {m[1]:7.3f} {m[2]:7.3f}")
    print('(block order_in_read, kit scorer; the report gives 0.538 / 0.663 / 0.712)')


def show_fold(P, pages, fold, only):
    pis = [i for i, pg in enumerate(pages) if pg['fold'] == fold]
    if not pis:
        sys.exit(f'unknown fold {fold}; run without arguments to list the test spreads')
    for n, i in enumerate(pis, 1):
        if only and n != only:
            continue
        pg = pages[i]; R = pg['runs']; L = pg['lines']
        prob = {(k, q): p for k, q, p in P['edges'][i]}
        order = run_order(pg, P['edges'][i], P['t'])
        print(f'\n== {fold}, page {n}: {len(L)} OCR lines, {len(R)} runs, {len(set(pg["boxes"]))} OCR boxes; '
              f'jump threshold t = {P["t"]:.3f}')
        prev = None
        for k in order:
            r = R[k]; first = L[r[0]][:18]
            if prev is not None and k != prev + 1:
                p = prob.get((prev, k))
                why = f'jump, classifier {p:.2f}' if p is not None and p >= P['t'] else 'new chain'
                print(f'   -> {why}')
            print(f'  r{k:<3d} {len(r):2d} col.  box {pg["boxes"][r[0]]:>16s}  「{first}…」')
            prev = k


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--fold'); ap.add_argument('--page', type=int)
    a = ap.parse_args(); P, pages = load()
    if a.fold:
        show_fold(P, pages, a.fold, a.page)
    else:
        scores(P, pages)
