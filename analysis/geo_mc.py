"""Listwise successor as a multiple-choice question: for run k, show A's end and the geometry ranker's top-N
candidate starts (options A.., in ranker order) plus "Z: none of these"; the model answers one letter and we read the
distribution over letters (comparable across candidates, unlike independent yes/no scores).

Items come from geo_rank.py output (rank_cv*.json, P1's predicted runs on open_lines_dev) with human-derived gold
(analysis/human_labels.py): gold = the option holding the human successor's run, Z when the article ends or the
successor is not offered. Runs whose last line has no human label get no gold (kept for inference, not training).

    ACTX/BCTX env (default 2/2): context lines from the end of run k / the start of each candidate.
    build (CPU):  python ../analysis/geo_mc.py build runs/geo_out runs/geo_mc        -> items_cv{0,1}.jsonl, train_cv{0,1}.jsonl
    infer (GPU):  python ../analysis/geo_mc.py infer runs/geo_mc --cv 0 --model M [--adapter D] [--tag T] [--limit N]
                  -> runs/geo_mc/mc_<tag>_cv0.json  [[item idx, [p per option..., p_Z]], ...] + top-1 accuracy printout
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_pairs as G   # noqa: E402

N_OPT = 8
ACTX = int(os.environ.get('ACTX', 2))   # lines shown from the end of run k (default 2 = original prompt)
BCTX = int(os.environ.get('BCTX', 2))   # lines shown from the start of each candidate run
XBOX = os.environ.get('XBOX', '0') == '1'   # context may cross run boundaries inside the box
LET = 'ABCDEFGH'
SYSTEM = G.SYSTEM
Q = ("OCR text from one newspaper page (vertical columns read top to bottom, columns right to left; □ = unreadable).\n"
     "Below is the END of a stretch of text (its last columns), then {n} candidate stretches that might continue it.\n"
     "Which candidate is read right after it, i.e. the same article flows from the end into that candidate's start "
     "(a headline followed by its own body text also counts)? If none of them continues it (the article ends here or "
     "continues elsewhere), answer Z. Answer with one letter.\n\nEND:\n{a}\n\n{opts}\nZ: none of these")

if XBOX:
    Q = Q.replace('\n\nEND:', ' Lines marked · are earlier text of the same box shown only as context (the END stretch '
                  'is the unmarked lines); candidates may show a few lines past their own start.\n\nEND:')


def where(P, R, k, q):
    a = R[k][-1]; b = R[q][0]; ka, pa = P.where[a]; kb, pb = P.where[b]
    if ka == kb:
        off = pb - pa
        return f'same box, {abs(off)} column{"s" if abs(off) != 1 else ""} {"after" if off > 0 else "before"}'
    return P.relation(ka, kb)


def item(P, R, k, cands):
    a = R[k][-ACTX:]
    if XBOX:   # extend backwards through earlier lines of the same box (box order), marked '·'
        kb, pos = P.where[R[k][-1]]; ids = P.bx[kb][1]; a = ids[max(0, pos - ACTX + 1):pos + 1]
    A = '\n'.join(f'  [{P.col_desc(i)}]{"·" if i not in R[k] else ""} {P.L[i]}' for i in a)
    opts = []
    for j, q in enumerate(cands):
        ys = R[q][:BCTX]
        if XBOX:
            kb, pos = P.where[R[q][0]]; ys = P.bx[kb][1][pos:pos + BCTX]
        opts.append(f'{LET[j]} ({where(P, R, k, q)}):\n' + '\n'.join(f'  [{P.col_desc(i)}] {P.L[i]}' for i in ys))
    return Q.format(n=len(cands), a=A, opts='\n'.join(opts))


def build(src, out):
    import human_labels as H
    os.makedirs(out, exist_ok=True); rng = random.Random(0)
    for cv in (0, 1):
        rk = json.load(open(os.path.join(src, f'rank_cv{cv}{H.SUF}.json')))
        op = json.load(open(os.path.join(src, f'open_P1_cv{cv}.json')))
        items, train, dev = [], [], []
        for pi, (rp, pg) in enumerate(zip(rk, op)):
            P = G.Page(pg['lines'], pg['boxes']); R = rp['runs']; first = {r[0]: k for k, r in enumerate(R)}
            hs, _ = H.human_succ(pg['fold'], P.L)
            for ks, c in rp['cands'].items():
                k = int(ks); cands = [q for q, _ in c[:N_OPT]]
                if not cands:
                    continue
                s = hs[R[k][-1]]; lab = H.key_of(pg['fold'], P.L[R[k][-1]]) is not None
                gold = None
                if lab:
                    g = first.get(s) if s is not None else None
                    gold = LET[cands.index(g)] if g in cands else 'Z'
                u = item(P, R, k, cands)
                items.append({'page': pi, 'k': k, 'cands': cands, 'gold': gold, 'end': rp['end'][ks], 'user': u})
                if gold is not None:
                    train.append({'system': SYSTEM, 'user': u, 'target': gold})
                    if gold != 'Z' and cands[LET.index(gold)] != k + 1:     # deviation-only items (q14dev)
                        dev.append(train[-1])
        with open(os.path.join(out, f'items_cv{cv}.jsonl'), 'w') as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
        rng.shuffle(train)
        with open(os.path.join(out, f'train_cv{cv}.jsonl'), 'w') as f:     # items OF half cv: train the model for half 1-cv
            for t in train:
                f.write(json.dumps(t, ensure_ascii=False) + '\n')
        rng.shuffle(dev)
        with open(os.path.join(out, f'traindev_cv{cv}.jsonl'), 'w') as f:
            for t in dev:
                f.write(json.dumps(t, ensure_ascii=False) + '\n')
        from collections import Counter
        print(f'cv{cv} items {len(items)} labelled {len(train)} deviation-only {len(dev)} gold dist', Counter(t['target'] for t in train).most_common())


def infer(a):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    items = [json.loads(l) for l in open(os.path.join(a.dir, f'items_cv{a.cv}.jsonl'))]
    if a.limit:
        items = [it for it in items if it['gold'] is not None][:a.limit]
    if a.t2s:
        import opencc
        _c = opencc.OpenCC('t2s').convert
        for it in items:
            it['user'] = _c(it['user'])
    mm = {'limit_mm_per_prompt': {'image': 1}} if items and 'img' in items[0] else {}
    llm = LLM(model=a.model, max_model_len=int(os.environ.get('MAXLEN', 4096)), gpu_memory_utilization=0.9, **mm,
              **({'max_num_seqs': int(os.environ['MAXSEQS'])} if os.environ.get('MAXSEQS') else {}), seed=0, enable_lora=bool(a.adapter),
              max_lora_rank=64, enable_prefix_caching=True, tensor_parallel_size=a.tp)
    lora = LoRARequest('mc', 1, a.adapter) if a.adapter else None
    kw = {'chat_template_kwargs': {'enable_thinking': False}} if os.environ.get('NOTHINK') == '1' else {}   # Qwen3+ models
    if items and 'img' in items[0]:           # image items (analysis/vl_items.py): crop + text
        import base64, io, vl_items as VL
        def url(it):
            buf = io.BytesIO(); VL.render(it['img'], os.environ['VL_IMAGES']).save(buf, format='JPEG', quality=90)
            return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
        conv = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url(it)}}, {"type": "text", "text": it['user']}]}] for it in items]
    else:
        conv = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": it['user']}] for it in items]
    outs = llm.chat(conv, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20), lora_request=lora, use_tqdm=False, **kw)
    res, hit, n, hitZ, nZ, hitD, nD = [], 0, 0, 0, 0, 0, 0
    for idx, (it, o) in enumerate(zip(items, outs)):
        opts = LET[:len(it['cands'])] + 'Z'; pr = {c: 0.0 for c in opts}
        for v in (o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}).values():
            t = (v.decoded_token or '').strip().upper()
            if t in pr:
                pr[t] += math.exp(v.logprob)
        s = sum(pr.values()) or 1.0; ps = [round(pr[c] / s, 4) for c in opts]
        res.append([idx, ps])
        if it['gold'] is not None:
            best = opts[max(range(len(ps)), key=ps.__getitem__)]
            if it['gold'] == 'Z':
                nZ += 1; hitZ += best == 'Z'
            else:
                n += 1; hit += best == it['gold']
                if it['cands'][LET.index(it['gold'])] != it['k'] + 1:      # deviation: gold is not box order's next run
                    nD += 1; hitD += best == it['gold']
    tag = a.tag or 'zs'
    json.dump({'limit': a.limit, 'res': res}, open(os.path.join(a.dir, f'mc_{tag}_cv{a.cv}.json'), 'w'))
    rank1 = sum(it['gold'] == 'A' for it in items if it['gold'] not in (None, 'Z')) / max(1, n)
    print(f'{tag} cv{a.cv}: items {len(items)} | gold offered: model top-1 {hit / max(1, n):.3f} (geometry ranker '
          f'top-1 {rank1:.3f}, n {n}) | deviation gold: model top-1 {hitD / max(1, nD):.3f} (n {nD}) | gold Z: model says Z '
          f'{hitZ / max(1, nZ):.3f} (n {nZ})', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build(sys.argv[2], sys.argv[3])
    else:
        ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('dir'); ap.add_argument('--cv', type=int, default=0)
        ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct'); ap.add_argument('--adapter'); ap.add_argument('--tag')
        ap.add_argument('--limit', type=int, default=0); ap.add_argument('--tp', type=int, default=1)
        ap.add_argument('--t2s', action='store_true')
        infer(ap.parse_args())
