"""Test pages, image cutting: per dev-half adapter j write TD/open_VC_t{j}_cv{j}.json (lines/boxes of runs/geo_test's P1x
files, boundary = that adapter's image P(join)), and print the threshold on the MEAN of the two that gives the same
number of joins as the text P1x mean at 0.8 on test (label-free; same rule as vl_cut_runs.py on dev).
TAG may be 'a,b': image P = mean over those cutters.
MIXTEXT=1: boundary = mean(image P, text P1x P) instead of the image P alone (same join-count matching).
    python ../analysis/vl_cut_testruns.py runs/geo_test runs/vl_cut_test q9cut runs/geo_test_vc   -> prints the threshold
"""
import json, os, sys
src, vd, tag, dst = sys.argv[1:5]; os.makedirs(dst, exist_ok=True)
MIX = os.environ.get('MIXTEXT') == '1'
JFRAC = float(os.environ.get('JFRAC', 1.0))   # fewer joins (same fraction as on dev)
items = [json.loads(l) for l in open(os.path.join(vd, 'items_cv2.jsonl'))]
tags = tag.split(',')                       # several tags: mean of their P (cut ensemble)
pv = [[sum(x) / len(x) for x in zip(*(json.load(open(os.path.join(vd, f'vc_{t}_t{j}_cv2.json'))) for t in tags))]
      for j in (0, 1)]
olds = [json.load(open(os.path.join(src, f'open_P1x_t{j}_cv{j}.json'))) for j in (0, 1)]
n_old = 0
for pa, pb in zip(*olds):
    bb = dict(pb['boundary']); n_old += sum((p + bb[i]) / 2 >= 0.8 for i, p in pa['boundary'])
if MIX:
    tb = [[dict(pg['boundary']) for pg in op] for op in olds]
    pv = [[(p + tb[j][it['page']][it['i']]) / 2 for it, p in zip(items, pv[j])] for j in (0, 1)]
for j in (0, 1):
    op = olds[j]; d = [{} for _ in op]
    for it, p in zip(items, pv[j]):
        d[it['page']][it['i']] = p
    for pg, x in zip(op, d):
        pg['boundary'] = [[i, p] for i, p in sorted(x.items())]
    json.dump(op, open(os.path.join(dst, f'open_VC_t{j}_cv{j}.json'), 'w'), ensure_ascii=False)
m = sorted(((a + b) / 2 for a, b in zip(*pv)), reverse=True)
n_old = int(JFRAC * n_old)
print(f'{m[n_old - 1]:.6f}')
print(f'text joins at 0.8 on test: {n_old}', file=sys.stderr)
