"""Newspaper task, ASSEMBLY stage, for the trace-reading engineer: the page readings are fixed (open layout + open
reader); the engineer writes assemble(pages, llm), which turns each page's read lines into the page's final text and
may call an open text model. No hints about how to assemble: only the pipeline, the plug-in point, traces, a score.
Runs on the cluster (framework/run_engineer.sh framework/task_assemble.py --rounds 3).
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'ecpo')); sys.path.insert(0, os.path.join(ROOT, 'dsl'))
import trace as TR  # noqa: E402
import engineer2 as E2  # noqa: E402
import eval_ecpo as EV  # noqa: E402
import contiguity2 as C2  # noqa: E402

CL, JUMP, RDIR = os.environ.get('JIT_HOST', 'sc.stanford.edu'), os.environ.get('JIT_JUMP', 'scdt.stanford.edu'), os.environ.get('STARTER_REMOTE', '~/cs224v-starter')
ENG = os.path.join(ROOT, 'preds/ecpo/eng'); PAGES = os.path.join(ROOT, 'data/ecpo_churro/pages')
BASE = {'dev': 'f0_dev', 'test': 'e2_test'}
ON_CLUSTER = os.path.isdir(RDIR) and os.path.samefile(RDIR, os.path.abspath(ROOT))


def sh(cmd, timeout=180):
    try:
        return subprocess.run(cmd if ON_CLUSTER else f"ssh -J {JUMP} {CL} 'cd {RDIR}; {cmd}'", shell=True,
                              capture_output=True, text=True, timeout=timeout, cwd=RDIR if ON_CLUSTER else None)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 1, '', 'timeout')


class AssembleTask:
    name = 'newspapers-assembly'
    description = (
        "Transcribe folds (two facing pages) of a 1920s-30s Chinese newspaper (vertical columns, right to left). "
        "Fixed upstream pipeline: an open vision model gives a layout (boxes) -> each box is cropped and cut into pieces "
        "-> an open 3B OCR model reads each piece line by line (one printed column per line). The result per page is a "
        "list of read lines with the box each came from, in pipeline order. The final step, assemble, turns each page's "
        "lines into the page's text; it is the only part you change. Score per fold: the average of (a) character F1 "
        "against a human transcription (order-free) and (b) reading-order quality: the human transcription is split into "
        "its paragraphs (titles, body paragraphs); for each paragraph found in the output, 1 / (number of separate pieces "
        "it appears in), averaged weighted by length, with paragraphs missing from the output counting 0. The order of "
        "paragraphs relative to each other does not matter. Character F1 must not get worse.")
    hook_doc = """    def assemble(pages, llm): return [text_of_page, ...]
        pages: list of pages (all folds of the split, in order); each page is a list of lines
               {"box": "x,y,w,h" (0-1000 frame of the fold image), "text": str} in pipeline order.
        llm(prompts: list[str], max_tokens=4000, adapter=None) -> list[str]: an open text model (Qwen2.5-32B-Instruct,
               greedy, 32k context); adapter='<name>' uses a model you taught with the teach tool instead (one base
               model per run). Batch your prompts in ONE call where possible; at most 3000 prompts per run.
        Return one string per page (same order). Every page must be returned; text you drop is lost."""

    teach_doc = ("For this task the step is assemble: the inputs are the dev pages (or single boxes) as numbered lines "
                 "'{i} | {box} | {text}'; your prompt template must contain {lines}. The taught model is then available "
                 "inside assemble as llm(prompts, adapter=name) (prompt it with the same template).")
    teach_schema = {"type": "object", "properties": {
        "name": {"type": "string", "description": "short id for the adapter"},
        "prompt": {"type": "string", "description": "prompt template containing {lines}"},
        "system": {"type": "string"},
        "base": {"type": "string", "enum": ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-14B-Instruct"]},
        "unit": {"type": "string", "enum": ["page", "box"], "description": "one prompt per page or per layout box"},
        "augment": {"type": "integer", "description": "extra training copies per labelled unit with its boxes shuffled and lines renumbered (integers in the reference answer that are line numbers are remapped); 0 = none"}},
        "required": ["name", "prompt", "base"]}
    MAX_TEACH, USD = 2, 6.0

    def __init__(self, split='dev'):
        self.split = split; self.taught = 0

    def teach(self, args):
        import re as _re
        if self.taught >= self.MAX_TEACH:
            return f'teach budget used up ({self.MAX_TEACH} per run)'
        if '{lines}' not in args.get('prompt', ''):
            return 'prompt must contain {lines}'
        name = _re.sub(r'[^A-Za-z0-9_]', '', args.get('name', 'x'))[:24] or 'x'
        spec = {"name": name, "prompt": args['prompt'], "system": args.get('system', ''), "base": args.get('base', 'Qwen/Qwen2.5-7B-Instruct'),
                "unit": args.get('unit', 'page'), "augment": min(10, int(args.get('augment', 0) or 0)), "usd": self.USD}
        res_path = os.path.join(ENG, f'teach_{name}.result.json')
        if not os.path.exists(res_path):
            json.dump(spec, open(os.path.join(ENG, f'teach_{name}.json'), 'w'), ensure_ascii=False)
            if not ON_CLUSTER:
                subprocess.run(f'rsync -az -e "ssh -J {JUMP}" {ENG}/teach_{name}.json {CL}:{RDIR}/preds/ecpo/eng/', shell=True)
            jid = sh(f"sbatch --parsable ecpo/run_teach_step.sh {name}").stdout.strip()
            while jid and sh(f"squeue -h -j {jid} | wc -l").stdout.strip() != '0':
                time.sleep(60)
        self.taught += 1
        return open(res_path).read() if os.path.exists(res_path) else 'teach job failed (no result)'


    def _path(self, tag, ext='.jsonl'):
        return os.path.join(ENG, f'{tag}_{self.split}{ext}')

    def traces(self, tag):
        dst = self._path(tag, '.asm_trace.jsonl')
        if os.path.exists(dst):
            return dst
        base = {j['fold']: j for j in map(json.loads, open(os.path.join(ENG, BASE[self.split] + '.jsonl')))}
        outp = {j['fold']: j for j in map(json.loads, open(self._path(tag)))}
        recs = []
        for fold, r in base.items():
            gt = EV.G.parse(open(os.path.join(EV.GT_DIR, fold + '.cir'), encoding='utf-8').read())
            segs = C2.segments(gt, 'block')
            o = outp.get(fold, {"text": '', "pages": []})
            sc = C2.score(fold, o['text'], 'block'); f1 = EV.score_one(fold, o['text'])['f1']
            pages = {}
            for z in r['zones']:
                for l in z['text'].split('\n'):
                    if l.strip():
                        pages.setdefault(z['zone'].split('.')[0], []).append((z['box'], l.strip()))
            steps = [{"step": "page_image", "unit": None, "input": {"image": os.path.join(PAGES, f"{self.split}_ecpo_{fold.replace('to', '+')}.jpg")},
                      "output": {"items": [z['box'] for z in r['zones']]}, "meta": {}}]
            page_texts = o.get('pages') or []
            sm = TR.segment_meta([EV.han(t) for t in page_texts], segs, EV.align) if page_texts else []
            for k, (sid, ls) in enumerate(sorted(pages.items())):
                inp = {"text": '\n'.join(f'{b} | {t}' for b, t in ls)}
                out = {"text": page_texts[k] if k < len(page_texts) else ''}
                steps.append({"step": "assemble", "unit": sid, "input": inp, "output": out,
                              "meta": TR.auto_meta(inp, out, {"in_lines": len(ls), **(sm[k] if k < len(sm) else {})})})
            recs.append({"item": fold, "score": (f1 + sc['contiguity2']) / 2, "char_f1": f1, **sc, "steps": steps})
        TR.write(dst, recs)
        return dst

    def image(self, ref):
        return ref

    def evaluate(self, tag, code):
        summ = self._path(tag, '.summary.json')
        if code is not None and not os.path.exists(summ):
            open(os.path.join(ENG, f'{tag}.py'), 'w').write(code)
            if not ON_CLUSTER:
                subprocess.run(f'rsync -az -e "ssh -J {JUMP}" {ENG}/{tag}.py {CL}:{RDIR}/preds/ecpo/eng/', shell=True)
        if not os.path.exists(summ):
            jid = ''
            for _ in range(10):
                jid = sh(f"sbatch --parsable ecpo/run_assemble.sh {tag} {self.split}").stdout.strip()
                if jid.isdigit():
                    break
                time.sleep(30)
            while sh(f"squeue -h -j {jid} | wc -l").stdout.strip() != '0':
                time.sleep(60)
        if not os.path.exists(summ):
            return None
        j = json.load(open(summ)); self.last = j
        return (j['f1'] + j['contiguity2']) / 2


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--start', default='a0'); ap.add_argument('--first', type=int, default=1); ap.add_argument('--prefix', default='a')
    a = ap.parse_args()
    t = AssembleTask('dev')
    code = open(os.path.join(ENG, a.start + '.py')).read() if a.start != 'a0' else ''
    logf = os.path.join(ENG, f'engineer2_{a.prefix}_log.md')
    hist = [l.strip() for l in open(logf)] if os.path.exists(logf) else None
    best_tag, best, hist = E2.run(t, rounds=a.rounds, start_tag=a.start, start_code=code, history=hist, first=a.first, prefix=a.prefix)
    tt = AssembleTask('test')
    print('HELD-OUT test', a.start, tt.evaluate(a.start, None), json.dumps(getattr(tt, 'last', {})), flush=True)
    if best_tag != a.start:
        print('HELD-OUT test', best_tag, tt.evaluate(best_tag, open(os.path.join(ENG, best_tag + '.py')).read()), json.dumps(getattr(tt, 'last', {})), flush=True)
    print('BEST', best_tag, best)
    open(logf, 'a').write('\n'.join(hist) + '\n')
