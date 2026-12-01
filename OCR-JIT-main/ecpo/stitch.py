"""Semantic stitching (open text model): the printed lines (columns) of each page, read separately by the pipeline,
are grouped into articles and ordered by meaning. Input: a hook_pipeline output (zones with box + text). Output: the
same records with 'text' rebuilt from the model's grouping (lines it omits are appended, so nothing is lost).

    python ecpo/stitch.py IN.jsonl OUT.jsonl --model Qwen/Qwen2.5-32B-Instruct [--adapter DIR]
"""
import argparse, json, os, re

SYSTEM = "You group the OCR lines of a newspaper page into articles in reading order."

PROMPT = """Below are the printed lines of ONE page of a 1920s-30s Chinese newspaper (traditional characters, vertical
columns read top to bottom, right to left). An OCR system cut the page into boxes and read each box column by
column, so the lines come in box order, not in article order: one article can be spread over several boxes, and a
box can hold pieces of several articles. Each line is listed as  id | box (x,y,w,h on a 0-1000 page frame) | text.

Group the lines into articles (or adverts, notices, headers) and put each group in reading order, so that every
article reads as one continuous text: headline first, then each sentence continuing into the next line. Use the
meaning of the text (a sentence that runs on, a new headline, a dateline such as 重慶廿一日電) and the positions.
Every id must appear exactly once.
Answer with JSON only: {{"groups": [[id, id, ...], [id, ...], ...]}}

{lines}"""


def page_lines(rec):
    pages = {}
    for z in rec['zones']:
        sid = z['zone'].split('.')[0]
        for l in z['text'].split('\n'):
            if l.strip():
                pages.setdefault(sid, []).append((z['box'], l.strip()))
    return pages


def parse_groups(t, n):
    m = re.search(r'\{.*\}', t, re.S)
    try:
        g = json.loads(m.group(0))['groups'] if m else []
    except Exception:   # noqa: BLE001
        g = []
    seen, order = set(), []
    for grp in g:
        for i in grp if isinstance(grp, list) else []:
            if isinstance(i, int) and 0 <= i < n and i not in seen:
                seen.add(i); order.append(i)
    return order + [i for i in range(n) if i not in seen], len(seen) / max(1, n)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--model', default='Qwen/Qwen2.5-32B-Instruct'); ap.add_argument('--adapter'); ap.add_argument('--tp', type=int, default=1)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    recs = [json.loads(l) for l in open(a.inp)]
    jobs = []
    for r in recs:
        for sid, ls in page_lines(r).items():
            body = '\n'.join(f'{i} | {b} | {t}' for i, (b, t) in enumerate(ls))
            jobs.append((r['fold'], sid, ls, PROMPT.format(lines=body)))
    llm = LLM(model=a.model, max_model_len=32768, gpu_memory_utilization=0.9, seed=0, tensor_parallel_size=a.tp,
              enable_lora=bool(a.adapter), max_lora_rank=64)
    outs = llm.chat([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for *_, p in jobs], SamplingParams(temperature=0.0, max_tokens=8000),
                    lora_request=LoRARequest('s', 1, a.adapter) if a.adapter else None)
    texts, cov = {}, []
    for (fold, sid, ls, _), o in zip(jobs, outs):
        order, c = parse_groups(o.outputs[0].text, len(ls)); cov.append(c)
        texts.setdefault(fold, []).append('\n'.join(ls[i][1] for i in order))
    with open(a.out, 'w') as fo:
        for r in recs:
            fo.write(json.dumps({"fold": r['fold'], "text": '\n'.join(texts.get(r['fold'], []))}, ensure_ascii=False) + '\n')
    print('pages', len(jobs), 'mean share of ids placed by the model', round(sum(cov) / len(cov), 3))


if __name__ == '__main__':
    main()
