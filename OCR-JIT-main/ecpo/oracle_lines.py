"""Upper bound for 'read first, then group by meaning': split a pipeline's output into its printed lines (columns),
assign each line to the human block it matches best (3-gram overlap), and regroup lines by block in the order of
their position inside the block. A semantic stitcher (an open text model) could at best do this."""
import json, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'dsl'))
import eval_ecpo as EV, churroir as G  # noqa: E402
import contiguity2 as C2  # noqa: E402


def grams(s, k=3):
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def regroup(fold, lines):
    gt = G.parse(open(os.path.join(EV.GT_DIR, fold + '.cir'), encoding='utf-8').read())
    blocks = C2.segments(gt, 'block'); bg = [grams(b) for b in blocks]
    keyed, unmatched = [], []
    for n, l in enumerate(lines):
        h = EV.han(l)
        if len(h) < 3:
            unmatched.append((n, l)); continue
        g = grams(h); sc = [len(g & x) for x in bg]
        b = max(range(len(sc)), key=sc.__getitem__) if sc and max(sc) else None
        if b is None:
            unmatched.append((n, l)); continue
        hits = [blocks[b].find(h[i:i + 3]) for i in range(0, len(h) - 2, 2)]
        hits = [x for x in hits if x >= 0]
        keyed.append((b, st.median(hits) if hits else 0, n, l))
    keyed.sort()
    return '\n'.join([l for *_, l in keyed] + [l for _, l in unmatched])


if __name__ == '__main__':
    for t in sys.argv[1:]:
        rows = [(j['fold'], [l for z in j['zones'] for l in z['text'].split('\n') if l.strip()]) for j in map(json.loads, open(f'preds/ecpo/eng/{t}_test.jsonl'))]
        print(f'{t:10s} lines/fold {st.mean(len(ls) for _, ls in rows):.0f}')
        print('   as is          ', C2.summary([(f, '\n'.join(ls)) for f, ls in rows], 'block'))
        print('   lines regrouped', C2.summary([(f, regroup(f, ls)) for f, ls in rows], 'block'), flush=True)
