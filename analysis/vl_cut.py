"""Image cutting step: "is line i+1 read right after line i (same article)?" for adjacent columns inside a box, asked
with a page crop (the box's columns around i, plus a strip above for headlines) and the P3 text prompt (2 lines each
side + geometry). Labels = Claude's own groups (LABELS=claude_own). Replaces / is compared with the text P1x model.
    build (CPU): LABELS=claude_own python ../analysis/vl_cut.py build runs/geo_out_x runs/vl_cut
                 -> items_cv{0,1}.jsonl (all in-box pairs, gold yes/no), train_cv{0,1}.jsonl (all splits + as many joins)
    train (GPU): python ../analysis/vl_sft.py --base Qwen/Qwen3.5-9B --data runs/vl_cut/train_cv1.jsonl --out runs/vc_TAG_cv0 ...
    infer (GPU): python ../analysis/vl_cut.py infer runs/vl_cut --cv 0 --model Qwen/Qwen3.5-9B --adapter runs/vc_TAG_cv0 --tag TAG
    eval  (CPU): python ../analysis/vl_cut.py eval runs/vl_cut runs/geo_out_x TAG   (vs P1x on the same pairs)
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NOTE = ("The image shows this part of the page: the box holding A's last column and B's first column (vertical columns, "
        "read right to left) and the space above it. Look for printed rules, headlines, larger type or blank space between "
        "A and B.\n\n")


def crop_of(P, i, G):
    k, pos = P.where[i]; x, y, w, h = G.box_xywh(P.bx[k][0]); n = len(P.bx[k][1])
    xl = x + w * (1 - min(n, pos + 4) / n); xr = x + w * (1 - max(0, pos - 2) / n)
    return [max(0, xl - 10), max(0, y - 40), min(1000, xr + 10), min(1000, y + h + 10)]


def build(src, dst):
    import geo_pairs as G, human_labels as H
    assert H.LABELS == 'claude_own'
    os.makedirs(dst, exist_ok=True); rng = random.Random(0)
    for cv in (0, 1):
        op = json.load(open(os.path.join(src, f'open_P1_cv{cv}.json'))); items = []
        for pi, pg in enumerate(op):
            P = G.Page(pg['lines'], pg['boxes']); sc, _ = H.human_succ(pg['fold'], P.L)
            for i in range(len(P.L) - 1):
                if P.B[i] != P.B[i + 1]:
                    continue
                items.append({'page': pi, 'i': i, 'gold': 'yes' if sc[i] == i + 1 else 'no',
                              'user': NOTE + G.boundary_q(P, i, 'P3'), 'img': {'fold': pg['fold'], 'crop': crop_of(P, i, G)}})
        with open(os.path.join(dst, f'items_cv{cv}.jsonl'), 'w') as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
        no = [it for it in items if it['gold'] == 'no']; yes = [it for it in items if it['gold'] == 'yes']
        tr = no + rng.sample(yes, min(len(yes), len(no))); rng.shuffle(tr)
        with open(os.path.join(dst, f'train_cv{cv}.jsonl'), 'w') as f:
            for it in tr:
                f.write(json.dumps({'system': G.SYSTEM, 'user': it['user'], 'target': it['gold'], 'img': it['img']},
                                   ensure_ascii=False) + '\n')
        print(f'cv{cv}: pairs {len(items)} (split {len(no)}), train {len(tr)}', flush=True)


def infer(a):
    import base64, io
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    import geo_pairs as G, vl_items as VL
    items = [json.loads(l) for l in open(os.path.join(a.dir, f'items_cv{a.cv}.jsonl'))]
    llm = LLM(model=a.model, max_model_len=int(os.environ.get('MAXLEN', 8192)), gpu_memory_utilization=0.9,
              limit_mm_per_prompt={'image': 1}, max_num_seqs=int(os.environ.get('MAXSEQS', 64)), seed=0,
              enable_lora=bool(a.adapter), max_lora_rank=64, enable_prefix_caching=True)
    lora = LoRARequest('vc', 1, a.adapter) if a.adapter else None

    def url(it):
        buf = io.BytesIO(); VL.render(it['img'], os.environ['VL_IMAGES']).save(buf, format='JPEG', quality=90)
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
    res = []
    for s in range(0, len(items), 2000):          # chunks: keeps the base64 images out of memory all at once
        part = items[s:s + 2000]
        conv = [[{"role": "system", "content": G.SYSTEM}, {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url(it)}}, {"type": "text", "text": it['user']}]}] for it in part]
        outs = llm.chat(conv, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20), lora_request=lora, use_tqdm=False,
                        chat_template_kwargs={'enable_thinking': False})
        for it, o in zip(part, outs):
            pr = {'yes': 0.0, 'no': 0.0}
            for v in (o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}).values():
                t = (v.decoded_token or '').strip().lower()
                if t in pr:
                    pr[t] += math.exp(v.logprob)
            res.append(round(pr['yes'] / ((pr['yes'] + pr['no']) or 1.0), 5))
    json.dump(res, open(os.path.join(a.dir, f'vc_{a.tag}_cv{a.cv}.json'), 'w'))
    acc = sum((p >= 0.5) == (it['gold'] == 'yes') for p, it in zip(res, items) if it['gold']) / max(1, sum(bool(it['gold']) for it in items))
    print(f'{a.tag} cv{a.cv}: pairs {len(items)} acc@0.5 {acc:.3f}', flush=True)


def auc(ps, ys):
    pos = sorted(p for p, y in zip(ps, ys) if y); neg = sorted(p for p, y in zip(ps, ys) if not y)
    import bisect
    return sum(bisect.bisect_left(neg, p) + 0.5 * (bisect.bisect_right(neg, p) - bisect.bisect_left(neg, p)) for p in pos) / max(1, len(pos) * len(neg))


def evaluate(d, src, tag):
    for cv in (0, 1):
        items = [json.loads(l) for l in open(os.path.join(d, f'items_cv{cv}.jsonl'))]
        op = json.load(open(os.path.join(src, f'open_P1_cv{cv}.json')))
        bp = [dict((i, p) for i, p in pg['boundary']) for pg in op]
        old = [bp[it['page']].get(it['i'], 0.0) for it in items]
        new = json.load(open(os.path.join(d, f'vc_{tag}_cv{cv}.json'))); ys = [it['gold'] == 'yes' for it in items]
        ns = sum(not y for y in ys); nj = len(ys) - ns
        print(f'== cv{cv}: pairs {len(ys)}, true splits {ns}; AUC text P1x {auc(old, ys):.3f} | image {auc(new, ys):.3f}')
        for t in (0.5, 0.8, 0.9, 0.95, 0.99):     # at P1x's threshold t: missed-join rate; image at the same missed rate
            miss = sum(y and p < t for p, y in zip(old, ys)) / nj; wo = sum(not y and p >= t for p, y in zip(old, ys))
            srt = sorted(p for p, y in zip(new, ys) if y); tn = srt[min(len(srt) - 1, int(miss * len(srt)))]
            wn = sum(not y and p >= tn for p, y in zip(new, ys))
            print(f'   text t={t}: missed joins {miss:.0%}, wrong joins {wo} ({wo / ns:.0%}) | image, same missed rate: '
                  f'wrong joins {wn} ({wn / ns:.0%})')


def build_test(src, dst):            # test pages (runs/geo_test/open_P1_cv2.json): all in-box pairs, no labels
    import geo_pairs as G
    os.makedirs(dst, exist_ok=True); op = json.load(open(os.path.join(src, 'open_P1_cv2.json'))); n = 0
    with open(os.path.join(dst, 'items_cv2.jsonl'), 'w') as f:
        for pi, pg in enumerate(op):
            P = G.Page(pg['lines'], pg['boxes'])
            for i in range(len(P.L) - 1):
                if P.B[i] == P.B[i + 1]:
                    f.write(json.dumps({'page': pi, 'i': i, 'gold': None, 'user': NOTE + G.boundary_q(P, i, 'P3'),
                                        'img': {'fold': pg['fold'], 'crop': crop_of(P, i, G)}}, ensure_ascii=False) + '\n'); n += 1
    print('test pairs', n, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'build_test':
        build_test(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'build':
        build(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'eval':
        evaluate(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('dir'); ap.add_argument('--cv', type=int)
        ap.add_argument('--model'); ap.add_argument('--adapter'); ap.add_argument('--tag')
        infer(ap.parse_args())
