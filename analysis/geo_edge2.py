"""Two-sided deviation-edge classifier. For every run k and every option q != k+1 of its multiple-choice item:
  k side (does k's article continue elsewhere?): geometry of k's end, end classifier, LM p(k+1), p(Z), ranker
  q side (does q start mid-article with a foreign predecessor?): geometry of q's start, LM/ranker score that q-1's
         item gave to q (= "q follows q-1"), q-1's end probability, first character of q
  pair: LM and ranker score of q in k's item, its rank, LM+ranker softmax
Label: q is k's successor (LABELS=claude|human for training; human for reporting). LightGBM on one half, applied to
the other; decoding = greedy over edges >= t with box order as fallback (geo_decode.DEFAULTS), t tuned on the other half.
    cd OCR-JIT-main && LABELS=claude .venv/bin/python ../analysis/geo_edge2.py runs/geo_mc_cl runs/geo_out q14dev _cl
"""
import importlib.util as iu, json, math, os, sys
from multiprocessing import Pool
import numpy as np
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MC, OUTD, TAG = sys.argv[1], sys.argv[2], sys.argv[3]; SUF = sys.argv[4] if len(sys.argv) > 4 else ''
sys.argv = sys.argv[:1] + [OUTD]                                      # geo_rank reads argv at import
import geo_pairs as G, geo_decode as D, contiguity2 as C2, human_labels as H, geo_rank as RK   # noqa: E402
_s = os.environ.get('LABELS'); os.environ['LABELS'] = 'human'
_sp = iu.spec_from_file_location('hl_h', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'human_labels.py'))
HH = iu.module_from_spec(_sp); _sp.loader.exec_module(HH); os.environ['LABELS'] = _s or 'human'
LAM = 2.0
TS = (0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
PUNCT = set('，。、；：」』！？）')


def softmax(s):
    m = max(s); e = [math.exp(x - m) for x in s]; z = sum(e); return [x / z for x in e]


UN = os.environ.get('UN')            # tag of geo_unary outputs (runs/geo_un/un_<UN>_cv*.json): adds k-end / q-cont LM probs
EMB = os.environ.get('EMB') == '1'   # adds bge-m3 similarities (MC dir emb_cv*.json)
GEO = os.environ.get('GEO') == '1'   # adds the geometry ranker's raw pair features (stacking, column alignment, ...)
BIG = os.environ.get('BIG') == '1'   # adds character-bigram PMI across the column break (A's last chars + B's first chars)
GROUP = os.environ.get('GROUP')      # idea 3 oracle: '1.0' / '0.9' ... = accuracy of a simulated same-article signal
                                     # (Claude's articles on the runs, each pair flipped with prob 1-acc); upper bound only
BACK = os.environ.get('BACK')        # 'DIR:TAG' of backward MC results (geo_mcb.py): adds P(k is q's predecessor) features
VER = os.environ.get('VER')          # 'DIR:TAG' of pair-verifier P(yes) (geo_ver.py + vl_cut.py infer): adds P(k->q), P(k->k+1)
MIX = os.environ.get('MIX')          # tag of a second MC model on the same items: its option probs are averaged with TAG's
_UNI, _BI, _N = {}, {}, 0
if BIG:                               # counts inside printed lines only (never across a line break), no labels used
    from collections import Counter as _C
    _u, _b = _C(), _C()
    for _r in map(json.loads, open(os.path.join(G.KIT, 'data/newspaper/open_lines_dev.jsonl'))):
        for _z in _r['zones']:
            for _l in _z['text'].split('\n'):
                _u.update(_l); _b.update(_l[i:i + 2] for i in range(len(_l) - 1))
    _UNI, _BI, _N = _u, _b, sum(_u.values())


def bigram_pmi(a, b):
    if not a or not b:
        return [-1, -1]
    x, y = a[-1], b[0]
    pmi = math.log((_BI.get(x + y, 0) + 0.1) * _N / ((_UNI.get(x, 0) + 1) * (_UNI.get(y, 0) + 1)))
    return [pmi, math.log(_BI.get(x + y, 0) + 1)]


def page_rows(a):
    pi, pg, rp, its, un, emb = a
    P = G.Page(pg['lines'], pg['boxes']); R = pg['runs']; first = {r[0]: k for k, r in enumerate(R)}
    succ = {}
    for name, M in (('y', H), ('yh', HH)):
        hs, _ = M.human_succ(pg['fold'], P.L)
        succ[name] = {k: (first.get(hs[r[-1]]) if hs[r[-1]] is not None else None,
                          M.key_of(pg['fold'], P.L[r[-1]]) is not None) for k, r in enumerate(R)}
    art = {}
    if GROUP:
        import random as _r
        rng = _r.Random(pi); acc = float(GROUP); prv = {q: k for k, (q, _) in succ['y'].items() if q is not None}
        for s0 in range(len(R)):
            if s0 in prv:
                continue
            j = s0
            while j is not None and j not in art:
                art[j] = s0; j = succ['y'][j][0]
        same = lambda a, b: int((art.get(a, -1 - a) == art.get(b, -2 - b)) == (rng.random() < acc))   # noqa: E731
    info = {}
    for it, ps in its:
        k, c = it['k'], it['cands']; sc = dict((q, s) for q, s in rp['cands'][str(k)])
        comb = softmax([math.log(max(p, 1e-6)) + LAM * sc[q] for q, p in zip(c, ps)]); rk = softmax([sc[q] for q in c])
        info[k] = (c, ps, comb, rk, sc)
    rows = []
    for k, (c, ps, comb, rk, sc) in info.items():
        i1 = c.index(k + 1) if k + 1 in c else None
        kf = RK.run_feats(P, R, k) + [rp['end'][str(k)], ps[i1] if i1 is not None else -1, ps[-1],
                                      comb[i1] if i1 is not None else -1, rk[i1] if i1 is not None else -1]
        order = sorted((j for j in range(len(c)) if c[j] != k + 1), key=lambda j: -comb[j])
        for rank, j in enumerate(order):
            q = c[j]; b = R[q][0]; kb, pb = P.where[b]
            qp = info.get(q - 1)                                       # q-1's item: how much did it want q?
            if qp is not None and q in qp[0]:
                jj = qp[0].index(q); qf = [qp[1][jj], qp[2][jj], qp[3][jj], 1]
            else:
                qf = [-1, -1, -1, 0]
            qf += [rp['end'].get(str(q - 1), -1), pb == 0, len(P.L[b]) / P.cap[kb], P.L[b][:1] in PUNCT,
                   P.L[R[q - 1][-1]][-1:] in PUNCT if q > 0 else -1]
            x = kf + qf + [ps[j], comb[j], rk[j], sc[q], rank, len(c), q > k, q - k]
            if UN:
                x += [un.get(f'{pi}|{k}|end', -1), un.get(f'{pi}|{q}|cont', -1), un.get(f'{pi}|{k + 1}|cont', -1)]
            if BIG:
                x += bigram_pmi(P.L[R[k][-1]], P.L[b]) + (bigram_pmi(P.L[R[k][-1]], P.L[R[k + 1][0]]) if k + 1 < len(R) else [-1, -1])
            if GEO:
                x += RK.pair_feats(P, R, k, q, rank)
            if GROUP:
                x += [same(k, q), same(k, k + 1), same(q - 1, q)]
            if BACK:
                x += emb.get(f'{pi}|b|{k}|{q}', [-1, -1]) + emb.get(f'{pi}|bZ|{q}', [-1, -1]) + emb.get(f'{pi}|b|{q - 1}|{q}', [-1, -1]) \
                    + emb.get(f'{pi}|b|{k}|{k + 1}', [-1, -1]) + emb.get(f'{pi}|bZ|{k + 1}', [-1, -1])
            if VER:
                x += [emb.get(f'{pi}|v|{k}|{q}', -1), emb.get(f'{pi}|v|{k}|{k + 1}', -1)]
            if CUTP:                                                 # how sure was the cutter at k's end / before q?
                x += [emb.get(f'{pi}|c|{R[k][-1]}', -1), emb.get(f'{pi}|c|{b - 1}', -1)]
            if UNV:
                x += [emb.get(f'{pi}|ue|{k}', -1), emb.get(f'{pi}|us|{q}', -1), emb.get(f'{pi}|us|{k + 1}', -1),
                      emb.get(f'{pi}|ue|{q - 1}', -1)]
            if COLG:
                from colgrid import grid_feats
                x += grid_feats(P, R[k][-1], b) + (grid_feats(P, R[k][-1], R[k + 1][0]) if k + 1 < len(R) else [-1] * 5)
            if EMB:
                x += emb.get(f'{pi}|{k}|{q}', [-1, -1]) + emb.get(f'{pi}|{k}|{k + 1}', [-1, -1])
            if TM:                                                   # teammate: k's end -> q's start, and -> k+1
                x += tm_x(emb, pi, R[k][-1], b) + (tm_x(emb, pi, R[k][-1], R[k + 1][0]) if k + 1 < len(R)
                                                   else [float('nan')] * (2 if TMSET == 'gc' else 7))
            y = None if not succ['y'][k][1] else int(succ['y'][k][0] == q)
            yh = None if not succ['yh'][k][1] else int(succ['yh'][k][0] == q)
            rows.append({'page': pi, 'k': k, 'q': q, 'x': x, 'y': y, 'yh': yh})
    return rows


def back_feats(cv):
    """backward MC -> {'pi|b|k|q': [p, rank], 'pi|bZ|q': [pZ, n options]}; test (cv 2) = mean of the two adapters."""
    d, tag = BACK.split(':'); items = [json.loads(l) for l in open(os.path.join(d, f'items_cv{cv}.jsonl'))]
    fs = [f'mc_{tag}_cv{cv}.json'] if cv < 2 else [f'mc_{tag}_t{j}_cv2.json' for j in (0, 1)]
    rs = [dict(json.load(open(os.path.join(d, f)))['res']) for f in fs]; out = {}
    for idx, it in enumerate(items):
        if idx not in rs[0]:
            continue
        ps = [sum(v) / len(rs) for v in zip(*(r[idx] for r in rs))]; pi, q = it['page'], it['q']
        order = sorted(range(len(it['cands'])), key=lambda j: -ps[j])
        for j, k in enumerate(it['cands']):
            out[f'{pi}|b|{k}|{q}'] = [ps[j], order.index(j)]
        out[f'{pi}|bZ|{q}'] = [ps[-1], len(it['cands'])]
    return out


UNV = os.environ.get('UNV')          # 'DEVDIR:DEVTAG:TESTDIR:TESTTAG' image END/START P(yes) per run (vl_end.py)


def unv_feats(cv):
    d, tag = (UNV.split(':')[:2] if cv < 2 else UNV.split(':')[2:4])
    items = [json.loads(l) for l in open(os.path.join(d, f'items_cv{cv}.jsonl'))]
    ps = json.load(open(os.path.join(d, f'vc_{tag}_cv{cv}.json')))
    return {f'{it["page"]}|u{it["kind"][0]}|{it["k"]}': p for it, p in zip(items, ps)}


COLG = os.environ.get('COLG') == '1'  # page column-grid relation of k's end -> q's start and -> k+1 (colgrid.py)
CUTP = os.environ.get('CUTP')        # 'DEVDIR:DEVTAG:TESTDIR:TESTTAG' image cutter P(join) per in-box line boundary


def cut_feats(cv):
    """image cutter -> {'pi|c|i': P(line i joins line i+1)}; dev = out-of-fold dev-half cutter, test = mean of _t0/_t1."""
    dd, dt, td, tt = CUTP.split(':'); d = dd if cv < 2 else td
    items = [json.loads(l) for l in open(os.path.join(d, f'items_cv{cv}.jsonl'))]
    fs = [f'vc_{dt}_cv{cv}.json'] if cv < 2 else [f'vc_{tt}_t{j}_cv2.json' for j in (0, 1)]
    ps = [json.load(open(os.path.join(d, f))) for f in fs]
    return {f'{it["page"]}|c|{it["i"]}': sum(v) / len(v) for it, *v in zip(items, *ps)}


def ver_feats(cv):
    """pair verifier -> {'pi|v|k|q': P(yes)}; test (cv 2) = mean of the two dev-half adapters."""
    d, tag = VER.split(':'); items = [json.loads(l) for l in open(os.path.join(d, f'items_cv{cv}.jsonl'))]
    fs = [f'vc_{tag}_cv{cv}.json'] if cv < 2 else [f'vc_{tag}_t{j}_cv2.json' for j in (0, 1)]
    rs = [json.load(open(os.path.join(d, f))) for f in fs]
    return {f"{it['page']}|v|{it['k']}|{it['q']}": sum(r[i] for r in rs) / len(rs) for i, it in enumerate(items)}


TM = os.environ.get('TM')            # 'DEVFILE:TESTFILE' teammate's line-pair features (geo, churro + raw geometry)
TMSET = os.environ.get('TMSET', 'all')   # 'gc' = geo + churro only, 'all' = + relation and raw offsets
_REL = {'below': 1, 'wrap': 2, 'wrap_2to5_cols': 3, 'other': 4, 'unknown': 5}


def tm_feats(cv, op):
    """teammate pairs -> {'pi|t|i|j': feats}; pages matched by fold + line texts. 'pi|tm' marks a matched page
    (absent pair on a matched page: geo = churro = 0 as the teammate defines, raw geometry unknown)."""
    from collections import defaultdict
    S = defaultdict(dict); F = defaultdict(dict)
    for r in map(json.loads, open(TM.split(':')[0 if cv < 2 else 1])):
        k = (r['fold'], r.get('surface', r.get('page'))); S[k][r['i']] = r['a']; S[k][r['j']] = r['b']
        f = [r['geo'], r['churro']]
        if TMSET == 'all':
            f += [_REL.get(r.get('geo_relation'), 0)] + [r.get(c, float('nan')) for c in ('geo_best_wrap', 'dx_cols', 'dy_chars', 'dtop_chars')]
        F[k][(r['i'], r['j'])] = f
    out, used = {}, set()
    for pi, pg in enumerate(op):
        L = pg['lines']
        m = [k for k in S if k[0] == pg['fold'] and k not in used and all(i < len(L) and L[i] == t for i, t in S[k].items())]
        if len(m) != 1:
            continue
        used.add(m[0]); out[f'{pi}|tm'] = 1
        for (i, j), f in F[m[0]].items():
            out[f'{pi}|t|{i}|{j}'] = f
    print(f'TM cv{cv}: matched {len(used)}/{len(op)} pages', flush=True)
    return out


def tm_x(emb, pi, i, j):
    n = 2 if TMSET == 'gc' else 7
    f = emb.get(f'{pi}|t|{i}|{j}')
    if f is not None:
        return list(f)
    if f'{pi}|tm' in emb:
        return [0, 0] + [float('nan')] * (n - 2)
    return [float('nan')] * n


def rows_of(cv):
    items = [json.loads(l) for l in open(os.path.join(MC, f'items_cv{cv}.jsonl'))]
    res = json.load(open(os.path.join(MC, f'mc_{TAG}_cv{cv}.json')))['res']
    if MIX:
        others = [dict((idx, ps) for idx, ps in json.load(open(os.path.join(MC, f'mc_{m}_cv{cv}.json')))['res'])
                  for m in MIX.split(',')]                     # MIX may list several tags (comma-separated)
        res = [(idx, [sum(v) / (1 + len(others)) for v in zip(ps, *(o[idx] for o in others))])
               for idx, ps in res if all(idx in o for o in others)]
    rk = json.load(open(os.path.join(OUTD, f'rank_cv{cv}{SUF}.json'))); op = json.load(open(os.path.join(OUTD, f'open_P1_cv{cv}.json')))
    byp = {}
    for idx, ps in res:
        byp.setdefault(items[idx]['page'], []).append((items[idx], ps))
    un = json.load(open(os.path.join(os.path.dirname(MC.rstrip('/')), 'geo_un', f'un_{UN}_cv{cv}.json'))) if UN else {}
    emb = json.load(open(os.path.join(MC, f'emb_cv{cv}.json'))) if EMB else {}
    if BACK:
        emb = dict(emb, **back_feats(cv))
    if VER:
        emb = dict(emb, **ver_feats(cv))
    if CUTP:
        emb = dict(emb, **cut_feats(cv))
    if UNV:
        emb = dict(emb, **unv_feats(cv))
    if TM:
        emb = dict(emb, **tm_feats(cv, op))
    with Pool(32) as p:
        out = p.map(page_rows, [(pi, op[pi], rk[pi], byp.get(pi, []), {key: v for key, v in un.items() if key.startswith(f'{pi}|')},
                                 {key: v for key, v in emb.items() if key.startswith(f'{pi}|')}) for pi in range(len(op))])
    return op, [r for o in out for r in o]


def decode_job(a):
    op, R, pr, t = a
    pages = [{'fold': p['fold'], 'lines': p['lines'], 'runs': p['runs'], 'successor': []} for p in op]
    for r, g in zip(R, pr):
        if g >= t:
            pages[r['page']]['successor'].append([r['k'], r['q'], float(g)])
    return t, C2.summary(D.texts(pages, t), 'block')['order_in_read']


if __name__ == '__main__':
    data = {cv: rows_of(cv) for cv in (0, 1)}; S, P = {}, {}
    for cv in (0, 1):
        tr = [r for r in data[1 - cv][1] if r['y'] is not None]
        clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20, verbose=-1)
        clf.fit(np.array([r['x'] for r in tr], float), np.array([r['y'] for r in tr]))
        R = data[cv][1]; pr = clf.predict_proba(np.array([r['x'] for r in R], float))[:, 1]; P[cv] = (R, pr)
        with Pool(len(TS)) as p:
            for t, s in p.map(decode_job, [(data[cv][0], R, pr, t) for t in TS]):
                S[(cv, t)] = s
        print(f'cv{cv}: trained on {len(tr)} pairs ({sum(r["y"] for r in tr)} positive, labels={H.LABELS})', flush=True)
    for cv in (0, 1):
        R, pr = P[cv]; ts = max(TS, key=lambda t: S[(1 - cv, t)])
        print(f'cv{cv} (human true deviation edges among pairs: {sum(r["yh"] or 0 for r in R)}):')
        for t in TS:
            sel = [r for r, g in zip(R, pr) if g >= t]
            print(f'   t={t}: {len(sel):4d} edges, right (human) {sum(r["yh"] or 0 for r in sel) / max(1, len(sel)):.2f}, page {S[(cv, t)]:.3f}')
        print(f'cv{cv}: cross-tuned t*={ts} -> page {S[(cv, ts)]:.3f}', flush=True)
