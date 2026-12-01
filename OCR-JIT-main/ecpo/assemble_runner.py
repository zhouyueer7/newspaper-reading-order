"""Runs an engineer-written assemble(pages, llm) step over a pipeline's zone readings and scores the result.
pages: one entry per page of a fold: list of {"box": "x,y,w,h", "text": line} in pipeline order.
llm(prompts, max_tokens=4000, adapter=None) -> list[str]: an OPEN text model (default Qwen2.5-32B-Instruct, vLLM,
greedy); adapter='<name>' uses a model taught by the engineer's teach pass (its own base, 7B/14B). One base per run.
    python ecpo/assemble_runner.py --inp preds/ecpo/eng/f0_dev.jsonl --hooks H.py --out OUT.jsonl
Writes OUT.jsonl ({fold, text}) and OUT.summary.json (f1, coverage, order_in_read, whole_in_read, contiguity2)."""
import argparse, importlib.util, json, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'dsl'))


def pages_of(rec):
    pages = {}
    for z in rec['zones']:
        for l in z['text'].split('\n'):
            if l.strip():
                pages.setdefault(z['zone'].split('.')[0], []).append({"box": z['box'], "text": l.strip()})
    return [pages[k] for k in sorted(pages)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--inp', required=True); ap.add_argument('--hooks'); ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='Qwen/Qwen2.5-32B-Instruct'); ap.add_argument('--max-prompts', type=int, default=3000)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.inp)]
    H = None
    if a.hooks:
        sp = importlib.util.spec_from_file_location('hooks', a.hooks); H = importlib.util.module_from_spec(sp); sp.loader.exec_module(H)
    state = {'llm': None, 'base': None, 'n': 0}
    ENG = os.path.join(HERE, '..', 'preds/ecpo/eng')

    def llm(prompts, max_tokens=4000, adapter=None):
        prompts = list(prompts)
        if state['n'] + len(prompts) > a.max_prompts:
            raise RuntimeError(f'llm budget: at most {a.max_prompts} prompts per run')
        state['n'] += len(prompts)
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        lora, base, sysm = None, a.model, []
        if adapter:
            t = json.load(open(os.path.join(ENG, f'teach_{adapter}.result.json')))
            if 'adapter' not in t:
                raise RuntimeError(f'teach {adapter} has no adapter: {t.get("error")}')
            lora, base, sysm = LoRARequest(adapter, abs(hash(adapter)) % 10**6 + 1, t['adapter']), t['base'], [{"role": "system", "content": t['system']}]
        if state['llm'] is None:
            state['llm'] = LLM(model=base, max_model_len=32768, gpu_memory_utilization=0.9, seed=0, enable_lora=True, max_lora_rank=64)
            state['base'] = base
        elif state['base'] != base:
            raise RuntimeError(f'one base model per run: already loaded {state["base"]}, asked for {base}')
        outs = state['llm'].chat([sysm + [{"role": "user", "content": p}] for p in prompts], SamplingParams(temperature=0.0, max_tokens=max_tokens), lora_request=lora)
        return [o.outputs[0].text for o in outs]

    allpages = [pages_of(r) for r in recs]
    texts = None
    if H is not None and hasattr(H, 'assemble'):
        try:
            flat = [p for ps in allpages for p in ps]
            res = H.assemble(flat, llm)
            it = iter(res); texts = [['' if t is None else str(t) for t in [next(it) for _ in ps]] for ps in allpages]
        except Exception as e:   # noqa: BLE001
            print('assemble failed:', repr(e)[:500], flush=True); texts = None
    if texts is None:
        texts = [['\n'.join(l['text'] for l in p) for p in ps] for ps in allpages]
    import eval_ecpo as EV, contiguity2 as C2  # noqa: E402
    rows = []
    with open(a.out, 'w') as fo:
        for r, ps in zip(recs, texts):
            t = '\n'.join(ps); rows.append((r['fold'], t))
            fo.write(json.dumps({"fold": r['fold'], "text": t, "pages": ps}, ensure_ascii=False) + '\n')
    s = C2.summary(rows, 'block'); s['f1'] = round(st.mean(EV.score_one(f, t)['f1'] for f, t in rows), 4)
    s['llm_prompts'] = state['n']; s['folds'] = len(rows)
    json.dump(s, open(a.out.replace('.jsonl', '.summary.json'), 'w')); print(s)


if __name__ == '__main__':
    main()
