"""The engineer's TEACH pass for the newspaper assembly step: specialise an open text model to the reference on this
step. Given the engineer's spec (prompt template, base model, unit), the reference (Claude) answers the prompt on the
DEV inputs of the step (never test), an open model is LoRA-taught on (prompt, reference answer), and its agreement with
the reference on held-out dev folds is reported. Runs as a cluster job (API calls from the cluster).
    python ecpo/teach_step.py preds/ecpo/eng/teach_<name>.json
spec: {"name", "prompt": "... {lines} ...", "system": "", "base": "Qwen/Qwen2.5-7B-Instruct" | "Qwen/Qwen2.5-14B-Instruct",
       "unit": "page" | "box", "line_format": "{i} | {box} | {text}", "usd": 6}
"""
import concurrent.futures as cf, difflib, hashlib, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from assemble_runner import pages_of  # noqa: E402

from agent_ecpo import cost  # noqa: E402

ROOT = os.path.join(HERE, '..'); ENG = os.path.join(ROOT, 'preds/ecpo/eng')
BASES = {'Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-14B-Instruct'}


def render(spec, g):
    fmt = spec.get('line_format', '{i} | {box} | {text}')
    return spec['prompt'].replace('{lines}', '\n'.join(fmt.format(i=i, box=l['box'], text=l['text']) for i, l in enumerate(g)))


def augment(spec, g, answer, n, rng):
    """n variants of one labelled unit: its boxes in a random order, lines renumbered, and every integer in the
    reference answer that is a line number remapped accordingly (for answers that refer to lines by number)."""
    import re
    boxes = []
    for i, l in enumerate(g):
        if not boxes or boxes[-1][0] != l['box']:
            boxes.append((l['box'], []))
        boxes[-1][1].append(i)
    out = []
    for _ in range(n):
        order = [i for _, ids in rng.sample(boxes, len(boxes)) for i in ids]
        new = {o: k for k, o in enumerate(order)}
        ans = re.sub(r'(?<![\d.])\d+(?![\d.])', lambda m: str(new.get(int(m.group(0)), m.group(0))), answer)
        out.append((render(spec, [g[o] for o in order]), ans))
    return out


def units(spec):
    """(fold, prompt, lines) for every unit of the dev split."""
    out = []
    for r in map(json.loads, open(os.path.join(ENG, 'f0_dev.jsonl'))):
        for page in pages_of(r):
            groups = [page] if spec.get('unit', 'page') == 'page' else [[l for l in page if l['box'] == b] for b in dict.fromkeys(l['box'] for l in page)]
            for g in groups:
                out.append((r['fold'], render(spec, g), g))
    return out


def main():
    spec = json.load(open(sys.argv[1])); name = spec['name']
    base = spec.get('base', 'Qwen/Qwen2.5-7B-Instruct')
    res_path = os.path.join(ENG, f'teach_{name}.result.json')
    if base not in BASES:
        json.dump({"error": f"base must be one of {sorted(BASES)}"}, open(res_path, 'w')); return
    us = units(spec)
    held = lambda f: int(hashlib.md5(f.encode()).hexdigest(), 16) % 7 == 0     # ~15% of dev folds held out
    lab_path = os.path.join(ENG, f'teach_{name}.labels.jsonl'); spent = [0.0]; cap = float(spec.get('usd', 6))

    def one(u):
        if spent[0] >= cap:
            return u, None
        msgs = ([{"role": "system", "content": spec['system']}] if spec.get('system') else []) + [{"role": "user", "content": u[1]}]
        d = call_msgs(msgs); spent[0] += cost(d.get('usage'))
        return u, d['choices'][0]['message'].get('content') or ''

    old = {j['prompt']: j['answer'] for j in map(json.loads, open(lab_path))} if os.path.exists(lab_path) else {}
    if old and all(u[1] in old for u in us):          # same prompts already labelled under this name: no new calls
        labs = [(u, old[u[1]]) for u in us]
    else:
        with cf.ThreadPoolExecutor(6) as ex:
            labs = [(u, t) for u, t in ex.map(one, us) if t is not None]
    with open(lab_path, 'w') as fo:
        for (f, p, _), t in labs:
            fo.write(json.dumps({"fold": f, "prompt": p, "answer": t}, ensure_ascii=False) + '\n')
    import random
    rng = random.Random(0); k = int(spec.get('augment', 0))
    train = []
    for (f, p, g), t in labs:
        if not held(f):
            train.append((p, t)); train += augment(spec, g, t, k, rng) if k else []
    check = [(p, t) for (f, p, _), t in labs if held(f)]
    pairs = os.path.join(ENG, f'teach_{name}.pairs.jsonl')
    with open(pairs, 'w') as fo:
        for p, t in train:
            fo.write(json.dumps({"system": spec.get('system') or 'You are a helpful assistant.', "user": p, "target": t}, ensure_ascii=False) + '\n')
    out = os.path.join(ROOT, 'runs', f'teach_{name}')
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'apps/text_sft.py'), '--base', base, '--data', pairs, '--out', out,
                        '--epochs', str(spec.get('epochs', 3)), '--max-len', '16384', '--rank', '32'], capture_output=True, text=True)
    if r.returncode:
        json.dump({"error": 'training failed: ' + r.stderr[-800:]}, open(res_path, 'w')); return
    agree, sample = None, None
    if check:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        llm = LLM(model=base, max_model_len=32768, gpu_memory_utilization=0.9, enable_lora=True, max_lora_rank=64, seed=0)
        sysm = [{"role": "system", "content": spec.get('system') or 'You are a helpful assistant.'}]
        o = llm.chat([sysm + [{"role": "user", "content": p}] for p, _ in check], SamplingParams(temperature=0.0, max_tokens=8000),
                     lora_request=LoRARequest(name, 1, out))
        sims = [difflib.SequenceMatcher(None, x.outputs[0].text, t).ratio() for x, (_, t) in zip(o, check)]
        agree = round(sum(sims) / len(sims), 3)
        sample = {"reference": check[0][1][:600], "student": o[0].outputs[0].text[:600]}
    json.dump({"name": name, "base": base, "adapter": out, "system": spec.get('system') or 'You are a helpful assistant.',
               "units_labelled": len(labs), "train_examples": len(train), "heldout_examples": len(check),
               "reference_usd": round(spent[0], 2), "heldout_agreement_with_reference": agree, "sample": sample},
              open(res_path, 'w'), ensure_ascii=False)
    print(open(res_path).read())


def call_msgs(msgs):
    import time, urllib.request
    from agent_ecpo import URL
    body = {"model": "claude-opus-5-5", "max_tokens": 16000, "messages": msgs}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {os.environ['LITELLM_KEY']}", "Content-Type": "application/json"})
    for k in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=1800))
        except Exception as e:   # noqa: BLE001
            err = e; time.sleep(20 * 2 ** k)
    raise RuntimeError(err)


if __name__ == '__main__':
    main()
