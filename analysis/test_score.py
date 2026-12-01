"""Milestone test run, CPU step 2 (after test_prep.py and geo_mc infer --cv 2 with both dev-half MC adapters).
  - edge threshold t*: chosen on dev only (cross-fitted edge classifier, best summed dev score of the two halves)
  - edge classifier refitted on all labelled dev rows (Claude's labels), applied to test; MC option probabilities on test
    = mean of the two dev-half models
  - ONE score on test (human GT, block order_in_read), plus box order on test for reference
    cd OCR-JIT-main && LABELS=claude_own .venv/bin/python ../analysis/test_score.py runs/geo_mc_x runs/geo_out_x q14rlcl runs/geo_test
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import lightgbm as lgb
MCD, DEV, TAG, TD = sys.argv[1:5]
sys.argv = sys.argv[:1] + [MCD, DEV, TAG, '_co']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_edge2 as E   # noqa: E402
assert E.H.LABELS == 'claude_own'
TEST_FOLDS = {json.loads(l)['fold'] for l in open(os.path.join(E.G.KIT, 'data/newspaper/open_lines_test.jsonl'))}
for M in (E.H, E.HH):                 # no label of any kind for a test page
    _hs, _ko = M.human_succ, M.key_of
    M.human_succ = (lambda f, L, _hs=_hs: ({i: None for i in range(len(L))}, 0) if f in TEST_FOLDS else _hs(f, L))
    M.key_of = (lambda f, l, _ko=_ko: None if f in TEST_FOLDS else _ko(f, l))


def test_rows():
    items = [json.loads(l) for l in open(os.path.join(TD, 'items_cv2.jsonl'))]
    tags = [TAG] + (E.MIX.split(',') if E.MIX else [])        # MIX: mean over every tag's two dev-half adapters
    rs = [dict(json.load(open(os.path.join(TD, f'mc_{g}_t{j}_cv2.json')))['res']) for g in tags for j in (0, 1)]
    assert all(len(r) == len(items) for r in rs)
    rk = json.load(open(os.path.join(TD, 'rank_cv2_co.json'))); op = json.load(open(os.path.join(TD, 'open_P1_cv2.json')))
    byp = {}
    for idx, it in enumerate(items):
        byp.setdefault(it['page'], []).append((it, [sum(v) / len(rs) for v in zip(*(r[idx] for r in rs))]))
    with Pool(32) as p:
        bk = E.back_feats(2) if E.BACK else {}
        if E.VER:
            bk = dict(bk, **E.ver_feats(2))
        if E.CUTP:
            bk = dict(bk, **E.cut_feats(2))
        if E.UNV:
            bk = dict(bk, **E.unv_feats(2))
        if E.TM:
            bk = dict(bk, **E.tm_feats(2, op))
        out = p.map(E.page_rows, [(pi, op[pi], rk[pi], byp.get(pi, []), {}, {key: v for key, v in bk.items() if key.startswith(f'{pi}|')})
                                  for pi in range(len(op))])
    R = [r for o in out for r in o]
    assert all(r['y'] is None and r['yh'] is None for r in R)
    return op, R


BAG = int(os.environ.get('BAG', 0))      # BAG=n: mean of n LightGBM fits on 80% row / feature subsamples


class _Bag:
    def __init__(self, ms):
        self.ms = ms

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.ms], axis=0)


def clf_fit(rows):
    tr = [r for r in rows if r['y'] is not None]
    X, y = np.array([r['x'] for r in tr], float), np.array([r['y'] for r in tr])
    if BAG:
        ms = [lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20, verbose=-1,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=s).fit(X, y) for s in range(BAG)]
        return _Bag(ms), len(tr)
    clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20, verbose=-1)
    clf.fit(X, y)
    return clf, len(tr)


if os.environ.get('FINE') == '1':                  # finer threshold grid around the useful range
    E.TS = (0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.15, 0.2, 0.3)
QMATCH = os.environ.get('QMATCH') == '1'           # test threshold = same edge RATE as t* gives on dev (label-free)


if __name__ == '__main__':
    data = {cv: E.rows_of(cv) for cv in (0, 1)}; S = {}; DEVPR = []
    for cv in (0, 1):                 # dev only: cross-fitted scores per threshold
        clf, _ = clf_fit(data[1 - cv][1]); R = data[cv][1]
        pr = clf.predict_proba(np.array([r['x'] for r in R], float))[:, 1]; DEVPR.append(pr)
        with Pool(len(E.TS)) as p:
            for t, s in p.map(E.decode_job, [(data[cv][0], R, pr, t) for t in E.TS]):
                S[(cv, t)] = s
    ts = max(E.TS, key=lambda t: S[(0, t)] + S[(1, t)])
    print('dev cross-fitted: ' + '  '.join(f't={t} {S[(0, t)]:.3f}/{S[(1, t)]:.3f}' for t in E.TS))
    print(f'chosen on dev: t*={ts} (dev {S[(0, ts)]:.3f} / {S[(1, ts)]:.3f})', flush=True)
    if os.environ.get('DEVONLY') == '1':            # model selection: stop before anything touches test
        sys.exit(0)
    clf, n = clf_fit(data[0][1] + data[1][1])
    op, R = test_rows(); pr = clf.predict_proba(np.array([r['x'] for r in R], float))[:, 1]
    print(f'edge classifier fitted on {n} dev pairs; test pages {len(op)}, candidate pairs {len(R)}, '
          f'edges >= t* {int((pr >= ts).sum())}', flush=True)
    if QMATCH:
        rate = float(np.mean(np.concatenate(DEVPR) >= ts)); t_dev = ts
        ts = float(np.quantile(pr, 1 - rate))
        print(f'QMATCH: dev edge rate at t*={t_dev} is {rate:.4f} -> test threshold {ts:.4f} '
              f'(test rate at t*: {float(np.mean(pr >= t_dev)):.4f})', flush=True)
    _, box = E.decode_job((op, R, pr, 2.0))      # no edge passes: box order (with the same P1 runs)
    _, ours = E.decode_job((op, R, pr, ts))
    print(f'TEST block order_in_read: box order {box:.3f} | ours {ours:.3f} ({ours - box:+.3f})', flush=True)
    if os.environ.get('TESTALL') == '1':            # diagnostic only (never used to choose): test at every threshold
        with Pool(len(E.TS)) as p:
            print('test at every t (diagnostic): ' + '  '.join(f't={t} {s:.3f}' for t, s in p.map(E.decode_job, [(op, R, pr, t) for t in E.TS])))
    if os.environ.get('DUMP'):                      # per-fold test scores for test_boot.py
        def per_fold(t):
            pages = [{'fold': p['fold'], 'lines': p['lines'], 'runs': p['runs'], 'successor': []} for p in op]
            for r, g in zip(R, pr):
                if g >= t:
                    pages[r['page']]['successor'].append([r['k'], r['q'], float(g)])
            return {f: E.C2.score(f, x, 'block')['order_in_read'] for f, x in E.D.texts(pages, t)}
        json.dump({'ours': per_fold(ts), 'box': per_fold(2.0)}, open(os.environ['DUMP'], 'w'))
    if os.environ.get('PRED'):                      # full test predictions for demos (analysis/demo_cases.py)
        E_ = [[] for _ in op]
        for r, g in zip(R, pr):
            E_[r['page']].append([r['k'], r['q'], round(float(g), 4)])
        pages = lambda t: [{'fold': p['fold'], 'lines': p['lines'], 'runs': p['runs'],  # noqa: E731
                            'successor': [e for e in E_[i] if e[2] >= t]} for i, p in enumerate(op)]
        json.dump({'t': ts, 'edges': E_, 'ours': dict(E.D.texts(pages(ts), ts)), 'box': dict(E.D.texts(pages(2.0), 2.0))},
                  open(os.environ['PRED'], 'w'), ensure_ascii=False)
