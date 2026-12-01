"""Planner on CATMuS: strata = script types; options = Opus, CHURRO zero-shot, CHURRO taught on Opus labels (+ loop
guard: looping outputs go to Opus). Profile on one half of the test bands (split by hand where a script has >1 hand,
else alternate bands), evaluate the chosen plan on the other half. Two judging modes:
  GT    - errors vs human transcriptions on the profile half
  noGT  - errors vs Opus on the profile half; bar = Opus self-disagreement (second pass) per script
"""
import collections, importlib.util, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import common as C  # noqa: E402
import planner as PL  # noqa: E402
spec = importlib.util.spec_from_file_location('cs', os.path.join(ROOT, 'catmus/score.py'))
cs = importlib.util.module_from_spec(spec); spec.loader.exec_module(cs)

OPUS_COST = 1.74 / 181          # measured $ per band
P = lambda f: {j['id']: j for j in map(json.loads, open(os.path.join(ROOT, 'preds/catmus', f)))}
G = {j['id']: j for j in map(json.loads, open(os.path.join(ROOT, 'data/catmus/test.jsonl')))}
O1, O2 = P('opus_test.jsonl'), P('opus_test_s2.jsonl')
SRC = {'opus': O1, 'zero-shot': P('churro_zs.jsonl'), 'taught(opus labels)': P(sys.argv[1] if len(sys.argv) > 1 else 'scale_opus_370.jsonl')}
L = {k: cs.letters(v['target']) for k, v in G.items()}


def text(opt, k):
    j = SRC[opt][k]
    loops = opt != 'opus' and (j.get('finish') == 'length' or len(cs.letters(j['pred'])) > 2 * len(L[k]))
    return (O1[k]['pred'], True) if loops else (j['pred'], False)   # loop guard: Opus redoes it


def cost(opt, k):
    return OPUS_COST if opt == 'opus' or text(opt, k)[1] else 0.0


def err(pred, ref):
    a, b = cs.letters(ref), cs.letters(pred)
    return C.editdistance.eval(a, b), max(1, len(a))


def split():
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, r in G.items():
        by[r['script']][r['hand']].append(k)
    prof, held = set(), set()
    for s, hands in by.items():
        hs = sorted(hands)
        if len(hs) > 1:
            for i, h in enumerate(hs):
                (prof if i % 2 == 0 else held).update(hands[h])
        else:
            ks = sorted(hands[hs[0]])
            prof.update(ks[0::2]); held.update(ks[1::2])
    return prof, held


def strata(keys, gt=True):
    out = []
    for s in sorted({G[k]['script'] for k in keys}):
        ks = [k for k in keys if G[k]['script'] == s]
        st = PL.Stratum(s, weight=sum(len(L[k]) for k in ks))
        for o in SRC:
            e = n = c = 0
            for k in ks:
                ref = G[k]['target'] if gt else O1[k]['pred']
                d, m = err(text(o, k)[0], ref); e += d; n += m; c += cost(o, k)
            st.options[o] = PL.Option(o, c / len(ks), e / n, len(ks))
        if not gt:   # Opus vs itself is 0 by construction; the bar is its self-disagreement
            d = n = 0
            for k in ks:
                x, m = err(O2[k]['pred'], O1[k]['pred']); d += x; n += m
            st.floor = d / n
        out.append(st)
    return out


def evaluate(plan, keys):
    e = n = c = 0
    for k in keys:
        o = plan.get(G[k]['script'], 'opus')
        d, m = err(text(o, k)[0], G[k]['target']); e += d; n += m; c += cost(o, k)
    return c / len(keys) / OPUS_COST, e / n


def main():
    prof, held = split()
    print(f'profile {len(prof)} bands, held-out {len(held)} bands')
    for name, plan in [('all opus', {}), ('all zero-shot', {s: 'zero-shot' for s in {r["script"] for r in G.values()}}),
                       ('all taught', {s: 'taught(opus labels)' for s in {r["script"] for r in G.values()}})]:
        c, e = evaluate(plan, held); print(f'{name:38s} cost {c:5.2f} x opus   error {e:.3f}')
    for gt in (True, False):
        S = strata(prof, gt)
        for delta in (0.0, 0.01, 0.02):
            plan = PL.plan_floor(S, 'opus', delta)
            c, e = evaluate(plan, held)
            tag = 'GT' if gt else 'noGT'
            print(f'floor plan [{tag}, delta {delta:.2f}]{"":10s} cost {c:5.2f} x opus   error {e:.3f}   ' +
                  ', '.join(f'{s[:5]}={o.split("(")[0][:7]}' for s, o in sorted(plan.items())))
    print('budget frontier (GT profile) -> held-out:')
    S = strata(prof, True)
    for p in PL.frontier(S, 20):
        c, e = evaluate(p, held)
        print(f'   cost {c:5.2f} x opus   error {e:.3f}   opus on: {sorted(s[:5] for s, o in p.items() if o == "opus")}')


if __name__ == '__main__':
    main()
