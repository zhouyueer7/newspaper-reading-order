"""End-to-end distillation of the agent: band image -> the agent's FINAL text (read + adjudication applied), one pass.

    python agent/e2e.py build --root <research repo>      # data/e2e_train.jsonl, data/e2e_test.jsonl
    python agent/e2e.py infer --adapter runs/e2e_churro --out preds/e2e_churro.jsonl   (cluster, vLLM)
    python agent/e2e.py score preds/e2e_churro.jsonl                  # vs teacher finals; agent students alongside

Train: bands of leaves 58-65 with a teacher trace; test: the 79 held-out bands of 66-68 (as in eval_agent).
"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import common as C  # noqa: E402

TEST = {'p_00066', 'p_00067', 'p_00068'}
TEST_FILE = 'data/e2e_test.jsonl'
STUDENTS = {'churro_agent': 'preds/students/agent_churro_sp', 'qwen8b_agent': 'preds/students/agent_q3vl8_sp',
            'pairA': 'preds/students/pairA', 'pairB': 'preds/students/pairB'}


def final(t):
    from agent import protocol as P
    p = t.get('parsed') or {}
    rd, adj = p.get('read') or {}, p.get('adjudicate') or {}
    if not rd.get('diplomatic'):
        return None
    return '\n'.join(l['text'] for l in P.apply_decisions(rd['diplomatic'],
                                                          adj.get('decisions') if isinstance(adj, dict) else None)[0])


def teacher():
    out = {}
    for p in glob.glob('traces_compact/*/*.json'):
        t = json.load(open(p))
        img = f"traces_compact/{t['leaf']}/{t['unit']}__unit.png"
        f = final(t)
        if f is not None and os.path.exists(img):
            out[(t['leaf'], t['unit'])] = (img, f, t['role'])
    return out


def build(root):
    T = teacher()
    with open('data/e2e_train.jsonl', 'w') as tr, open('data/e2e_test.jsonl', 'w') as te:
        for (leaf, unit), (img, f, role) in sorted(T.items()):
            rec = {"leaf": leaf, "unit": unit, "role": role, "image": os.path.join(root, img), "target": f}
            (te if leaf in TEST else tr).write(json.dumps(rec, ensure_ascii=False) + '\n')
    print({k: sum(1 for _ in open(f'data/e2e_{k}.jsonl')) for k in ('train', 'test')})


def mix(labels='preds/opus_ref.jsonl', lo=69, hi=109):
    """Add whole-region Opus single-shot readings of leaves lo..hi (never the test leaves) to the agent bands."""
    L = {(j['leaf'], j['region']): j['pred'] for j in map(json.loads, open(labels)) if 'error' not in j}
    leaves = {f'p_{i:05d}' for i in range(lo, hi + 1)} - TEST
    n = 0
    with open('data/e2e_mix.jsonl', 'w') as fo:
        fo.writelines(open('data/e2e_train.jsonl'))
        for r in C.load(leaves):
            t = L.get((r['leaf'], r['region']))
            if t is not None:
                fo.write(json.dumps({"leaf": r['leaf'], "unit": r['region'], "role": r['role'], "image": r['image'],
                                     "target": t}, ensure_ascii=False) + '\n')
                n += 1
    print('added', n, 'Opus regions from', len(leaves), 'leaves')


def infer(adapter, out, base='stanford-oval/churro-3B'):
    import tempfile, torch
    from PIL import Image
    from vllm import LLM, SamplingParams
    model_dir = base
    if adapter:
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        model_dir = tempfile.mkdtemp(dir=os.environ.get('TMPDIR', '/tmp'))
        m = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16)
        PeftModel.from_pretrained(m, adapter).merge_and_unload().save_pretrained(model_dir)
        AutoProcessor.from_pretrained(base).save_pretrained(model_dir)
        del m
    recs = [json.loads(l) for l in open(TEST_FILE)]
    llm = LLM(model=model_dir, max_model_len=16384, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs={"min_pixels": C.MIN_PIXELS, "max_pixels": C.MAX_PIXELS},
              gpu_memory_utilization=0.85, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=2048, repetition_penalty=1.05)
    msgs = [[{"role": "system", "content": C.SYSTEM},
             {"role": "user", "content": [{"type": "image_pil", "image_pil": Image.open(r['image']).convert('RGB')},
                                          {"type": "text", "text": C.USER}]}] for r in recs]
    with open(out, 'w') as fo:
        for r, o in zip(recs, llm.chat(msgs, sp)):
            fo.write(json.dumps({"leaf": r['leaf'], "unit": r['unit'], "pred": o.outputs[0].text.strip(),
                                 "finish": o.outputs[0].finish_reason}, ensure_ascii=False) + '\n')
    print('wrote', out)


def score(*runs):
    T = {k: v for k, v in teacher().items() if k[0] in TEST}
    systems = {os.path.basename(r): {(j['leaf'], j['unit']): j['pred'] for j in map(json.loads, open(r))} for r in runs}
    for name, d in STUDENTS.items():
        systems[name] = {}
        for p in glob.glob(f'{d}/*/*.json'):
            t = json.load(open(p))
            systems[name][(t['leaf'], t.get('unit', t['region']))] = final(t) or ''
    for name, pred in systems.items():
        e = n = 0
        by = {}
        for k, (_, ref, role) in T.items():
            a, b = C.skel_text(ref), C.skel_text(pred.get(k, ''))
            d = C.cer(b, a) * max(1, len(a))
            e += d; n += max(1, len(a))
            x = by.setdefault(role, [0, 0]); x[0] += d; x[1] += max(1, len(a))
        print(f'{name:28s} bands {sum(k in pred for k in T):3d}  skel CER vs teacher {e / n:.3f}  ',
              '  '.join(f'{r[:5]} {v[0] / v[1]:.2f}' for r, v in sorted(by.items())))


if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    cmd = sys.argv[1]
    if cmd == 'build':
        build(sys.argv[sys.argv.index('--root') + 1] if '--root' in sys.argv else os.getcwd())
    elif cmd == 'mix':
        mix()
    elif cmd == 'infer':
        g = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
        infer(g('--adapter'), g('--out'), g('--base', 'stanford-oval/churro-3B'))
    else:
        score(*sys.argv[2:])
