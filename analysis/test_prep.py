"""Milestone test run, CPU step 1 (after geo_infer SPLIT=test with both dev-half P1 adapters).
Pipeline = the one on Claude's own dev lines (open_lines_test comes from the same OCR run as Claude's lines):
  1. average the two P1 models' boundary probabilities, join at P >= BTHR (0.8) -> runs   (runs/geo_test/open_P1_cv2.json)
  2. geometry ranker + end classifier fitted on BOTH dev halves (LABELS=claude_own), applied to test (rank_cv2_co.json)
  3. multiple-choice items for test, same prompt as runs/geo_mc_x, no gold                  (items_cv2.jsonl)
No label is ever computed for a test page (label functions are stubbed for test folds); human GT on test is read only by
test_score.py for the final score.
    cd OCR-JIT-main && LABELS=claude_own .venv/bin/python ../analysis/test_prep.py runs/geo_out_x runs/geo_test P1x
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
DEV, TD, SRC = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = sys.argv[:1] + [DEV, SRC]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_pairs as G, geo_rank as RK, geo_mc as MC, human_labels as H   # noqa: E402
assert H.LABELS == 'claude_own', 'run with LABELS=claude_own'
BTHR = float(os.environ.get('BTHR', 0.8))
TEST_FOLDS = {json.loads(l)['fold'] for l in open(os.path.join(G.KIT, 'data/newspaper/open_lines_test.jsonl'))}
DEV_FOLDS = {json.loads(l)['fold'] for l in open(os.path.join(G.KIT, 'data/newspaper/claude_groups_dev.jsonl'))}
assert not TEST_FOLDS & DEV_FOLDS
_hs, _ko = H.human_succ, H.key_of


def human_succ(fold, L):           # test pages: no labels at all
    if fold in TEST_FOLDS:
        return {i: None for i in range(len(L))}, 0
    return _hs(fold, L)


def key_of(fold, line):
    return None if fold in TEST_FOLDS else _ko(fold, line)


H.human_succ, H.key_of = human_succ, key_of


def merged_runs():
    a, b = (json.load(open(os.path.join(TD, f'open_{SRC}_t{j}_cv{j}.json'))) for j in (0, 1))
    out = []
    for pa, pb in zip(a, b):
        assert pa['fold'] == pb['fold'] and pa['page'] == pb['page'] and pa['lines'] == pb['lines']
        bp = {i: (p + q) / 2 for (i, p), (_, q) in zip(pa['boundary'], pb['boundary'])}
        P = G.Page(pa['lines'], pa['boxes']); R = G.runs_from(P, lambda i: bp.get(i, 0) >= BTHR)
        out.append({'fold': pa['fold'], 'page': pa['page'], 'lines': pa['lines'], 'boxes': pa['boxes'], 'runs': R,
                    'boundary': [[i, round(p, 5)] for i, p in sorted(bp.items())], 'successor': []})
    return out


if __name__ == '__main__':
    test = merged_runs()
    assert {p['fold'] for p in test} <= TEST_FOLDS
    json.dump(test, open(os.path.join(TD, 'open_P1_cv2.json'), 'w'), ensure_ascii=False)
    print(f'test pages {len(test)} folds {len({p["fold"] for p in test})} lines {sum(len(p["lines"]) for p in test)} '
          f'runs {sum(len(p["runs"]) for p in test)}', flush=True)
    dev = [p for cv in (0, 1) for p in json.load(open(os.path.join(DEV, f'open_{SRC}_cv{cv}.json')))]
    with Pool(32) as p:
        dev_rows = p.map(RK.page_rows, dev); test_rows = p.map(RK.page_rows, test)
    assert not any(r['labelled'] or r['gold'] is not None for pr in test_rows for r in pr)
    rk, ec = RK.fit(dev_rows)
    rank, items = [], []
    for pi, (pg, pr) in enumerate(zip(test, test_rows)):
        cands, end = {}, {}
        for r in pr:
            sc = rk.predict(np.array(r['X'], float)) if r['X'] else []
            cands[r['k']] = [[q, round(float(s), 4)] for q, s in sorted(zip(r['pool'], sc), key=lambda x: -x[1])]
            end[r['k']] = round(float(ec.predict_proba(np.array([r['rf']], float))[0, 1]), 4)
        rank.append({'fold': pg['fold'], 'page': pg['page'], 'runs': pg['runs'], 'cands': cands, 'end': end})
        P = G.Page(pg['lines'], pg['boxes']); R = pg['runs']
        for ks, c in cands.items():
            cs = [q for q, _ in c[:MC.N_OPT]]
            if cs:
                items.append({'page': pi, 'k': ks, 'cands': cs, 'gold': None, 'end': end[ks], 'user': MC.item(P, R, ks, cs)})
    json.dump(rank, open(os.path.join(TD, f'rank_cv2{H.SUF}.json'), 'w'))
    with open(os.path.join(TD, 'items_cv2.jsonl'), 'w') as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    print(f'ranker fitted on {sum(len(x) for x in dev_rows)} dev runs; test items {len(items)}', flush=True)
