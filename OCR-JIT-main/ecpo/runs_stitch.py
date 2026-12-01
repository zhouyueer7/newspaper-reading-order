"""Assembly as small local decisions (hand-designed comparison for the engineer):
  boundary  - two consecutive lines of one box: does B continue A in the same article?   (yes/no)
  successor - a run (maximal same-article stretch of lines) and the runs in the 8 nearest boxes: which continues it?
Labels are DERIVED from the reference's page groupings (Claude's assembly step, ecpo/stitch_claude.py) - no new calls.
    python ecpo/runs_stitch.py pairs preds/ecpo/eng/stC_dev.jsonl data/runs_pairs.jsonl
    python ecpo/runs_stitch.py infer preds/ecpo/eng/e2_test.jsonl OUT.jsonl --model Qwen/Qwen2.5-7B-Instruct --adapter runs/runs7
"""
import argparse, json, os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import successor as S  # noqa: E402
from stitch import page_lines  # noqa: E402

SYSTEM = "You reconstruct articles from OCR lines of a 1920s-30s Chinese newspaper (vertical columns, right to left)."
BOUND = "Two consecutive OCR lines from the same layout box.\nA: {a}\nB: {b}\nDoes B continue A within the same article (headline lines count as part of their article)? Answer yes or no."
SUCC = "An OCR run (consecutive lines of one article) ends with:\n…{tail}\nWhich of these runs continues the same article right after it? (0 = none, the article ends here)\n{cands}\nAnswer with the number only."


def near_runs(k, R, B, K=8):
    rbox = [B[r[0]] for r in R]; bord = [b for b, _ in S.boxes_of(B)]
    x, y, w, h = map(float, rbox[k].split(','))

    def d(b):
        ox, oy, ow, oh = map(float, b.split(','))
        return max(0, x - (ox + ow)) + max(0, oy - (y + h)) + 0.2 * (abs(oy - y) + abs(ox + ow - x))
    nb = set(sorted(dict.fromkeys(bord), key=d)[:K + 1])
    return [q for q in range(len(R)) if q != k and rbox[q] in nb][:24]


def succ_prompt(k, R, L, cands):
    tail = ''.join(L[i] for i in R[k])[-40:]
    lines = '\n'.join(f'{n + 1}. {"".join(L[i] for i in R[q])[:40]}' for n, q in enumerate(cands))
    return SUCC.format(tail=tail, cands=lines)


def make_pairs(inp, out, balance=False):
    rng = random.Random(0); n = 0; rows = []
    with open(out, 'w') as fo:
        for j in map(json.loads, open(inp)):
            for sid, p in j['pages'].items():
                L, B = p['lines'], p['boxes']; m = re.search(r'\{.*\}', p['raw'], re.S)
                try:
                    g = json.loads(m.group(0))['groups']
                except Exception:   # noqa: BLE001
                    continue
                succ = S.labels([[i for i in grp if isinstance(i, int) and 0 <= i < len(L)] for grp in g], len(L))
                for i in range(len(L) - 1):
                    if B[i] == B[i + 1]:
                        rows.append(('b', {"system": SYSTEM, "user": BOUND.format(a=L[i], b=L[i + 1]), "target": 'yes' if succ[i] == i + 1 else 'no'}))
                R, cur = [], [0]
                for i in range(1, len(L)):
                    if succ[i - 1] == i and B[i] == B[i - 1]:
                        cur.append(i)
                    else:
                        R.append(cur); cur = [i]
                R.append(cur); first = {r[0]: k for k, r in enumerate(R)}
                for k, r in enumerate(R):
                    c = near_runs(k, R, B); rng.shuffle(c)
                    s = succ[r[-1]]; ans = c.index(first[s]) + 1 if (s is not None and s in first and first[s] in c) else 0
                    rows.append(('s', {"system": SYSTEM, "user": succ_prompt(k, R, L, c), "target": str(ans)}))
        if balance:     # equal numbers of the majority and minority answers per decision type
            keep = []
            for kind, major in (('b', 'yes'), ('s', '0')):
                mj = [r for k2, r in rows if k2 == kind and r['target'] == major]
                mn = [r for k2, r in rows if k2 == kind and r['target'] != major]
                keep += mn + rng.sample(mj, min(len(mj), len(mn)))
            rng.shuffle(keep); data = keep
        else:
            data = [r for _, r in rows]
        for r in data:
            fo.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
    print('pairs', n)


def first_token_probs(o):
    """{answer text: probability} for the first generated token (vLLM logprobs)."""
    import math
    lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
    return {v.decoded_token.strip(): math.exp(v.logprob) for v in lp.values()}


def infer(inp, out, model, adapter, thresh=0.0):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=0.9, seed=0, enable_lora=bool(adapter), max_lora_rank=64)
    lora = LoRARequest('r', 1, adapter) if adapter else None; sp = SamplingParams(temperature=0.0, max_tokens=4, logprobs=10)

    def ask(ps, default):
        """Greedy answer; with thresh > 0 an answer other than `default` is kept only if its first-token probability
        is at least thresh (cautious: when unsure, keep the pipeline's own order)."""
        outs = llm.chat([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in ps], sp, lora_request=lora)
        res = []
        for o in outs:
            t = o.outputs[0].text.strip()
            if thresh > 0 and not t.lower().startswith(default):
                pr = first_token_probs(o); top = max(pr.values()) if pr else 0
                if top < thresh:
                    t = default
            res.append(t)
        return res
    recs = [json.loads(l) for l in open(inp)]
    pages = [(r['fold'], sid, [t for _, t in ls], [b for b, _ in ls]) for r in recs for sid, ls in page_lines(r).items()]
    bq = [(pi, i) for pi, (_, _, L, B) in enumerate(pages) for i in range(len(L) - 1) if B[i] == B[i + 1]]
    ba = ask([BOUND.format(a=pages[pi][2][i], b=pages[pi][2][i + 1]) for pi, i in bq], 'yes')
    cont = {(pi, i): a.lower().startswith('y') for (pi, i), a in zip(bq, ba)}
    Rs, sq = [], []
    for pi, (_, _, L, B) in enumerate(pages):
        R, cur = [], [0]
        for i in range(1, len(L)):
            if cont.get((pi, i - 1)):
                cur.append(i)
            else:
                R.append(cur); cur = [i]
        R.append(cur); Rs.append(R)
        for k in range(len(R)):
            sq.append((pi, k, near_runs(k, R, B)))
    sa = ask([succ_prompt(k, Rs[pi], pages[pi][2], c) for pi, k, c in sq], '0')
    choice = {}
    for (pi, k, c), a in zip(sq, sa):
        m = re.match(r'\d+', a); v = int(m.group(0)) if m else 0
        choice[(pi, k)] = c[v - 1] if 1 <= v <= len(c) else None
    texts = {}
    for pi, (fold, sid, L, B) in enumerate(pages):
        R = Rs[pi]; order = S.decode(len(R), lambda k: choice.get((pi, k)))
        texts.setdefault(fold, []).append('\n'.join(L[i] for k in order for i in R[k]))
    with open(out, 'w') as fo:
        for r in recs:
            fo.write(json.dumps({"fold": r['fold'], "text": '\n'.join(texts.get(r['fold'], []))}, ensure_ascii=False) + '\n')
    json.dump({"boundary": [[pi, i, bool(cont[(pi, i)])] for pi, i in bq],
               "successor": [[pi, k, c, choice[(pi, k)]] for pi, k, c in sq],
               "pages": [[f, sid] for f, sid, _, _ in pages]}, open(out.replace('.jsonl', '.decisions.json'), 'w'))
    yes = sum(cont.values()) / max(1, len(cont)); linked = sum(v is not None for v in choice.values()) / max(1, len(choice))
    print('pages', len(pages), 'boundary qs', len(bq), 'share yes', round(yes, 3), 'successor qs', len(sq), 'share linked', round(linked, 3))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct'); ap.add_argument('--adapter'); ap.add_argument('--balance', action='store_true'); ap.add_argument('--thresh', type=float, default=0.0)
    a = ap.parse_args()
    make_pairs(a.inp, a.out, a.balance) if a.mode == 'pairs' else infer(a.inp, a.out, a.model, a.adapter, a.thresh)
