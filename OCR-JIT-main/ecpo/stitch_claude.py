"""Reference (Claude) executing the assembly step: the same prompt as ecpo/stitch.py on each page's open-pipeline
lines. Measures the teacher for this step, and its groupings become teaching targets for an open stitcher.
    LITELLM_KEY=... python ecpo/stitch_claude.py IN.jsonl OUT.jsonl --budget 5     (run on the cluster)
"""
import argparse, concurrent.futures as cf, json, os, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from stitch import PROMPT, page_lines, parse_groups  # noqa: E402
from agent_ecpo import URL, cost  # noqa: E402


def call(prompt):
    body = {"model": "claude-opus-5-5", "max_tokens": 16000, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {os.environ['LITELLM_KEY']}", "Content-Type": "application/json"})
    for k in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=1800))
        except Exception as e:   # noqa: BLE001
            err = e; time.sleep(20 * 2 ** k)
    raise RuntimeError(err)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--budget', type=float, default=5.0)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.inp)]
    jobs = [(r['fold'], sid, ls) for r in recs for sid, ls in page_lines(r).items()]
    spent = [0.0]

    def one(job):
        fold, sid, ls = job
        if spent[0] >= a.budget:
            return job, None, 0.0
        body = '\n'.join(f'{i} | {b} | {t}' for i, (b, t) in enumerate(ls))
        d = call(PROMPT.format(lines=body)); u = cost(d.get('usage')); spent[0] += u
        return job, d['choices'][0]['message'].get('content') or '', u

    res = {}
    with cf.ThreadPoolExecutor(6) as ex:
        for (fold, sid, ls), txt, u in ex.map(one, jobs):
            if txt is None:
                continue
            order, c = parse_groups(txt, len(ls))
            res.setdefault(fold, {})[sid] = {"order": order, "placed": c, "raw": txt, "usd": u, "lines": [t for _, t in ls], "boxes": [b for b, _ in ls]}
    with open(a.out, 'w') as fo:
        for r in recs:
            pg = res.get(r['fold'], {})
            text = '\n'.join('\n'.join(p['lines'][i] for i in p['order']) for _, p in sorted(pg.items()))
            fo.write(json.dumps({"fold": r['fold'], "text": text, "pages": pg}, ensure_ascii=False) + '\n')
    print('spent', round(spent[0], 2), 'pages', sum(len(v) for v in res.values()))


if __name__ == '__main__':
    main()
