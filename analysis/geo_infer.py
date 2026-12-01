"""GPU step for the pairwise stitcher (analysis/geo_pairs.py): P(yes) for every join on the held-out half.

  (a) teacher pages (claude_groups_dev, held-out half): every in-box pair, and every candidate of every GOLD run
      -> decision accuracy against Claude's labels
  (b) open_lines_dev (the real input, held-out half; INPUT=claude: Claude's own dev lines instead, and (a) is skipped): every in-box pair -> runs (P >= --bthr, default 0.8) -> every candidate of
      every predicted run -> decoded on CPU by analysis/geo_decode.py
    python ../analysis/geo_infer.py --variant P3 --cv 0 --adapter runs/geo_P3_cv0 --out runs/geo_out [--limit-pages 2]
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_pairs as G   # noqa: E402
from stitch import page_lines   # noqa: E402  (kit ecpo/, on sys.path via geo_pairs)

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True); ap.add_argument('--cv', type=int, required=True)
ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct'); ap.add_argument('--adapter')
ap.add_argument('--out', required=True); ap.add_argument('--tag', help='output name (default <variant>_cv<k>)'); ap.add_argument('--limit-pages', type=int, default=0)
ap.add_argument('--bthr', type=float, default=0.8,
                help='join two in-box lines only at P(yes) >= bthr: over-joining is costly, over-splitting nearly free (geo_oracle3)')
a = ap.parse_args()
half = json.load(open(os.path.join(G.KIT, 'runs/geo_pairs/split.json')))['issue_half']
held = lambda fold: half[G.issue(fold)] == a.cv   # noqa: E731

from vllm import LLM, SamplingParams   # noqa: E402
from vllm.lora.request import LoRARequest   # noqa: E402
llm = LLM(model=a.model, max_model_len=4096, gpu_memory_utilization=0.88, seed=0, enable_lora=bool(a.adapter),
          max_lora_rank=64, enable_prefix_caching=True)
lora = LoRARequest('geo', 1, a.adapter) if a.adapter else None
sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)


def p_yes(prompts):
    if not prompts:
        return []
    outs = llm.chat([[{"role": "system", "content": G.SYSTEM}, {"role": "user", "content": p}] for p in prompts], sp,
                    lora_request=lora, use_tqdm=False)
    res = []
    for o in outs:
        py = pn = 0.0
        for v in (o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}).values():
            t = (v.decoded_token or '').strip().lower()
            if t == 'yes':
                py += math.exp(v.logprob)
            elif t == 'no':
                pn += math.exp(v.logprob)
        res.append(py / (py + pn) if py + pn > 0 else 0.5)
    return res


def pairs_in_box(P):
    return [i for i in range(len(P.L) - 1) if P.B[i] == P.B[i + 1]]


os.makedirs(a.out, exist_ok=True); tag = a.tag or f'{a.variant}_cv{a.cv}'

# (b) open_lines: the real input (first, so a timeout still leaves the scored part)
# INPUT=claude: Claude's own dev lines (claude_groups_dev lines/boxes) as the input instead of open_lines_dev, so that
# Claude's labels need no transfer (open_lines_dev comes from a different OCR run; on test they are identical)
INPUT = os.environ.get('INPUT', 'open')
SPLIT = os.environ.get('SPLIT', 'dev')   # SPLIT=test: every page of open_lines_test, boundary questions only (milestone run)
op = []
if SPLIT == 'test':
    for r in map(json.loads, open(os.path.join(G.KIT, 'data/newspaper/open_lines_test.jsonl'))):
        for sid, ls in page_lines(r).items():
            op.append((r['fold'], sid, G.Page([t for _, t in ls], [b for b, _ in ls])))
elif INPUT == 'claude':
    op = [(f, s, P) for f, s, P, _ in G.teacher_pages() if held(f)]
else:
    for r in map(json.loads, open(os.path.join(G.KIT, 'data/newspaper/open_lines_dev.jsonl'))):
        if held(r['fold']):
            for sid, ls in page_lines(r).items():
                op.append((r['fold'], sid, G.Page([t for _, t in ls], [b for b, _ in ls])))
op = op[:a.limit_pages] if a.limit_pages else op
bq = [(n, i) for n, (_, _, P) in enumerate(op) for i in pairs_in_box(P)]
bp = dict(zip(bq, p_yes([G.boundary_q(op[n][2], i, a.variant) for n, i in bq])))
Rs = [G.runs_from(P, lambda i, n=n: bp.get((n, i), 0) >= a.bthr) for n, (_, _, P) in enumerate(op)]
sq = [] if SPLIT == 'test' else [(n, k, q) for n, (_, _, P) in enumerate(op) for k in range(len(Rs[n])) for q in G.candidates(P, Rs[n], k)]
spp = p_yes([G.successor_q(op[n][2], Rs[n], k, q, a.variant) for n, k, q in sq])
opened = [{'fold': f, 'page': s, 'lines': P.L, 'boxes': P.B, 'runs': Rs[n],
           'boundary': [[i, round(bp[(m, i)], 5)] for m, i in bq if m == n], 'successor': []} for n, (f, s, P) in enumerate(op)]
for (n, k, q), p in zip(sq, spp):
    opened[n]['successor'].append([k, q, round(p, 5)])
json.dump(opened, open(os.path.join(a.out, f'open_{tag}.json'), 'w'), ensure_ascii=False)
print('open pages', len(op), 'boundary qs', len(bq), 'successor qs', len(sq), flush=True)

if INPUT == 'claude' or SPLIT == 'test':   # (a) would score the same pages again
    sys.exit(0)
# (a) teacher pages (diagnostic: decision accuracy vs Claude)
tp = [x for x in G.teacher_pages() if held(x[0])]
tp = tp[:a.limit_pages] if a.limit_pages else tp
bq, sq = [], []
for n, (fold, sid, P, succ) in enumerate(tp):
    bq += [(n, i) for i in pairs_in_box(P)]
    R = G.runs_from(P, lambda i: succ[i] == i + 1)
    sq += [(n, k, q, R) for k in range(len(R)) for q in G.candidates(P, R, k)]
bp = p_yes([G.boundary_q(tp[n][2], i, a.variant) for n, i in bq])
spp = p_yes([G.successor_q(tp[n][2], R, k, q, a.variant) for n, k, q, R in sq])
teacher = [{'fold': f, 'page': s, 'boundary': [], 'successor': []} for f, s, _, _ in tp]
for (n, i), p in zip(bq, bp):
    teacher[n]['boundary'].append([i, round(p, 5), tp[n][3][i] == i + 1])
for (n, k, q, R), p in zip(sq, spp):
    teacher[n]['successor'].append([k, q, round(p, 5), tp[n][3][R[k][-1]] == R[q][0], tp[n][3][R[k][-1]] is None])
json.dump(teacher, open(os.path.join(a.out, f'teacher_{tag}.json'), 'w'))
print('teacher pages', len(tp), 'boundary qs', len(bq), 'successor qs', len(sq), flush=True)
