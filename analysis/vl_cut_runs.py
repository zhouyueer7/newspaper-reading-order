"""New runs from the image cutting model: copy OUTD's open_P1_cv*.json with the boundary probabilities of vl_cut
(runs/vl_cut/vc_TAG_cv*.json) and runs re-cut at the threshold that gives the SAME number of joins as the text model at
bthr 0.8 on that half (label-free matching, so only the choice of which pairs to join changes).
    python ../analysis/vl_cut_runs.py runs/geo_out_x runs/vl_cut q9cut runs/geo_out_vc
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_pairs as G   # noqa: E402
src, vd, tag, dst = sys.argv[1:5]; os.makedirs(dst, exist_ok=True); BTHR = float(os.environ.get('BTHR', 0.8))
JFRAC = float(os.environ.get('JFRAC', 1.0))   # fewer joins: keep this fraction of the text model's join count
for cv in (0, 1):
    op = json.load(open(os.path.join(src, f'open_P1_cv{cv}.json')))
    items = [json.loads(l) for l in open(os.path.join(vd, f'items_cv{cv}.jsonl'))]
    pv = json.load(open(os.path.join(vd, f'vc_{tag}_cv{cv}.json')))
    new = [{} for _ in op]
    for it, p in zip(items, pv):
        new[it['page']][it['i']] = p
    n_old = int(JFRAC * sum(sum(p >= BTHR for i, p in pg['boundary']) for pg in op))
    allp = sorted((p for d in new for p in d.values()), reverse=True); tv = allp[n_old - 1]
    for pg, d in zip(op, new):
        P = G.Page(pg['lines'], pg['boxes'])
        pg['runs'] = G.runs_from(P, lambda i: d.get(i, 0.0) >= tv)
        pg['boundary'] = [[i, round(p, 5)] for i, p in sorted(d.items())]
        pg['successor'] = []
    json.dump(op, open(os.path.join(dst, f'open_P1_cv{cv}.json'), 'w'), ensure_ascii=False)
    print(f'cv{cv}: text joins at {BTHR}: {n_old}; image threshold {tv:.4f}; runs {sum(len(pg["runs"]) for pg in op)}', flush=True)
