"""Trace-reading AI engineer (task-agnostic). It investigates pipeline traces with tools, then proposes hook code.

The engineer is told nothing about the domain's failure modes. It gets: the task's plug-in points (signatures and
what the objects are), a tool to summarise traces, tools to pick and inspect items, a Python sandbox over all traces,
and a proposal tool. Each proposal is evaluated by the task (dev split); the new traces come back for the next round.

Task adapter interface:
    task.name, task.hook_doc            plug-in points: signatures + object descriptions (no hints about failures)
    task.traces(tag) -> path            trace file of the run with hooks <tag> ('r0' = no hooks)
    task.image(ref) -> path             materialise an image_ref for viewing
    task.evaluate(tag, code) -> float   run the pipeline with this hooks file on the dev split, return the score
"""
import io, json, math, os, statistics, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from agent import teacher as T  # noqa: E402
T.MAX_OUT = 16000   # proposals carry whole files; 6000 tokens truncated them
import trace as TR  # noqa: E402

BRIEF = """You are an ML engineer. A pipeline built only from open models must match a reference system on the task
below. You can inspect execution traces of the current pipeline (every item: each step's input, output, metadata,
and the item's score against the reference; higher is better), analyse them with Python, and then improve the
pipeline by writing code for its plug-in points. Investigate first: find WHERE quality is lost and WHY, with
evidence from the traces. Then call propose() with one complete Python file defining the plug-in functions (standard
library, numpy and PIL only; deterministic; no network, no models other than those the plug-in points provide, no
access to reference outputs).
Task: {task}
Plug-in points:
{hooks}"""

TOOLS = [
    {"type": "function", "function": {"name": "overview", "description": "Steps, number of items/units, score distribution, and summaries of every metadata field per step.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "pick_items", "description": "List item ids with scores: order = worst | best | random.", "parameters": {"type": "object", "properties": {"order": {"type": "string"}, "n": {"type": "integer"}}, "required": ["order"]}}},
    {"type": "function", "function": {"name": "show_trace", "description": "Show one item's steps (inputs, outputs, metadata). Images of up to `images` step inputs are attached.", "parameters": {"type": "object", "properties": {"item": {"type": "string"}, "max_units": {"type": "integer"}, "images": {"type": "integer"}}, "required": ["item"]}}},
    {"type": "function", "function": {"name": "analyse", "description": "Run Python over all traces. Variable `traces` is the list of item records (see the trace format). Print what you want to see (<= 4000 chars returned).", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
    {"type": "function", "function": {"name": "propose", "description": "Submit the complete plug-in file. Ends the investigation for this round.", "parameters": {"type": "object", "properties": {"diagnosis": {"type": "string"}, "code": {"type": "string"}}, "required": ["diagnosis", "code"]}}},
]


SPENT = [0.0]   # $ spent by the engineer in this process (logged per round)


def summarise(traces):
    steps = {}
    for r in traces:
        for s in r['steps']:
            st = steps.setdefault(s['step'], {'n': 0, 'meta': {}})
            st['n'] += 1
            for k, v in (s.get('meta') or {}).items():
                st['meta'].setdefault(k, []).append(v)
    sc = sorted(r['score'] for r in traces)
    out = [f"{len(traces)} items; score mean {sum(sc) / len(sc):.3f}, min {sc[0]:.3f}, median {sc[len(sc) // 2]:.3f}, max {sc[-1]:.3f}"]
    for name, st in steps.items():
        out.append(f"step '{name}': {st['n']} records")
        for k, vs in st['meta'].items():
            if any(isinstance(v, (list, dict)) for v in vs):
                out.append(f"   {k}: per-unit list (see show_trace / analyse)"); continue
            nums = [v for v in vs if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if len(nums) == len(vs):
                q = sorted(nums)
                out.append(f"   {k}: mean {sum(q) / len(q):.2f}, p10 {q[len(q) // 10]:.2f}, median {q[len(q) // 2]:.2f}, p90 {q[9 * len(q) // 10]:.2f}")
            else:
                c = {}
                for v in vs:
                    c[str(v)] = c.get(str(v), 0) + 1
                out.append(f"   {k}: " + ', '.join(f'{a}={b}' for a, b in sorted(c.items(), key=lambda t: -t[1])[:6]))
    return '\n'.join(out)


def run_analysis(code, trace_path):
    prog = f"import json\ntraces=[json.loads(l) for l in open({trace_path!r})]\n" + code
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(prog)
    try:
        p = subprocess.run([sys.executable, '-I', f.name], capture_output=True, text=True, timeout=120)
        return (p.stdout + ('\nSTDERR:\n' + p.stderr[-1500:] if p.returncode else ''))[:4000]
    except subprocess.TimeoutExpired:
        return 'analysis timed out (120 s)'


def teach_tool(task):
    """The TEACH pass, offered when the task supports it: specialise an open model to the reference on one step."""
    return {"type": "function", "function": {"name": "teach", "description":
            "Specialise an open model to the reference on a step: the reference system answers YOUR prompt on that step's "
            "dev inputs, an open model is LoRA-taught on (prompt, reference answer) pairs, and you get back the adapter "
            "name and its agreement with the reference on held-out dev items. Slow (about an hour) and it pays for "
            "reference calls, so use it when code and prompting cannot make an open model do the step. "
            + task.teach_doc, "parameters": task.teach_schema}}


def investigate(task, tag, history, best_code, max_calls=30, log=print):
    tpath = task.traces(tag)
    traces = TR.read(tpath)
    byid = {str(r['item']): r for r in traces}
    msgs = [{"role": "system", "content": BRIEF.format(task=task.description, hooks=task.hook_doc)},
            {"role": "user", "content": [{"type": "text", "text":
             "History of attempts:\n" + ('\n'.join(history) or '(none)') + "\n\nCurrent best plug-in file:\n```python\n" +
             (best_code or '# none - all plug-in points are identity') + "\n```\nTrace format: " + TR.__doc__.split('A trace file is')[1][:1500] +
             "\nInvestigate the traces of the current best pipeline, then propose."}]}]
    tools = TOOLS + ([teach_tool(task)] if hasattr(task, 'teach') else [])
    for _ in range(max_calls):
        d = T.call(msgs, tools)
        SPENT[0] += T.cost(d.get('usage'))
        m = d['choices'][0]['message']
        calls = m.get('tool_calls') or []
        msgs.append({"role": "assistant", "content": m.get('content') or '', "tool_calls": calls} if calls else
                    {"role": "assistant", "content": m.get('content') or ''})
        if not calls:
            msgs.append({"role": "user", "content": [{"type": "text", "text": "Use the tools; finish with propose()."}]})
            continue
        images = []
        for c in calls:
            fn, args = c['function']['name'], json.loads(c['function'].get('arguments') or '{}')
            log(f'    tool {fn} {json.dumps(args)[:120]}')
            if fn == 'propose':
                try:                       # self-test: the proposal must at least compile and define hooks
                    compile(args.get('code', ''), 'hooks.py', 'exec')
                    ns = {}; exec(args.get('code', ''), ns)
                    bad = [h for h in ('layout_postprocess', 'crop_transform', 'text_postprocess', 'transform_input', 'repair_output', 'assemble') if h in args.get('code', '') and h not in ns]
                    if bad:
                        raise ValueError(f'functions not defined after exec: {bad}')
                    return args.get('diagnosis', ''), args.get('code', '')
                except Exception as e:     # noqa: BLE001 - tell the engineer and let it fix the file
                    msgs.append({"role": "tool", "tool_call_id": c['id'], "content": f'Proposal rejected before running: {type(e).__name__}: {e}. Fix the file and call propose() again with the complete file.'})
                    continue
            if fn == 'overview':
                res = summarise(traces)
            elif fn == 'pick_items':
                order, n = args.get('order', 'worst'), int(args.get('n', 5))
                rs = sorted(traces, key=lambda r: r['score'], reverse=(order == 'best'))
                if order == 'random':
                    import random; rs = random.Random(len(history)).sample(traces, min(n, len(traces)))
                res = '\n'.join(f"{r['item']}: score {r['score']:.3f}, {len(r['steps'])} step records" for r in rs[:n])
            elif fn == 'show_trace':
                r = byid.get(str(args['item']))
                if r is None:
                    res = 'no such item'
                else:
                    mu, ni = int(args.get('max_units', 6)), int(args.get('images', 2))
                    lines, shown = [f"item {r['item']} score {r['score']:.3f}"], 0
                    for s in r['steps'][: mu + 1]:
                        inp = {k: (v[:300] if isinstance(v, str) else v) for k, v in s['input'].items()}
                        out = {k: (v[:600] if isinstance(v, str) else (v[:20] if isinstance(v, list) else v)) for k, v in s['output'].items()}
                        lines.append(f"- step {s['step']} unit {s.get('unit')}: input {json.dumps(inp, ensure_ascii=False)[:400]}\n  output {json.dumps(out, ensure_ascii=False)[:900]}\n  meta {json.dumps(s.get('meta'))}")
                        ref = s['input'].get('image') or (task.image(s['input']['image_ref']) if 'image_ref' in s['input'] else None)
                        if ref and shown < ni:
                            images.append(ref); shown += 1
                    res = '\n'.join(lines)[:6000]
            elif fn == 'analyse':
                res = run_analysis(args.get('code', ''), tpath)
            elif fn == 'teach' and hasattr(task, 'teach'):
                res = task.teach(args)
                history.append(f'teach {args.get("name")}: ' + res[:300])
            else:
                res = 'unknown tool'
            msgs.append({"role": "tool", "tool_call_id": c['id'], "content": res})
        if images:
            msgs.append({"role": "user", "content": [{"type": "image", "path": p} for p in images[:3]] +
                         [{"type": "text", "text": "Images of the step inputs you asked to see (in order)."}]})
    return 'investigation budget exhausted', best_code


def run(task, rounds=4, margin=0.01, log=print, start_tag='r0', start_code='', history=None, prefix='v2r', first=1):
    best_tag, best_code = start_tag, start_code
    best = task.evaluate(start_tag, None)
    task.best_f1 = getattr(task, 'last', {}).get('f1', 0.0)
    history = (history or []) + [f'{start_tag}: score {best:.3f} under the current objective ' + json.dumps(getattr(task, 'last', {}))]
    for k in range(first, first + rounds):
        tag = f'{prefix}{k}'
        diag, code = investigate(task, best_tag, history, best_code, log=log)
        log(f'[{tag}] diagnosis: {diag[:500]}   (engineer spend so far ${SPENT[0]:.2f})')
        if not code.strip():
            history.append(f'{tag}: no code proposed'); continue
        s = task.evaluate(tag, code)
        parts = getattr(task, 'last', {})
        keep = s is not None and s > best + margin and parts.get('f1', 1) >= getattr(task, 'best_f1', 0) - margin
        if keep and parts:
            task.best_f1 = parts.get('f1', 0)
        history.append(f"{tag}: score {s if s is None else round(s, 3)} -> {'KEPT' if keep else 'rejected'}; idea: {diag[:300]}")
        log(history[-1])
        if keep:
            best, best_tag, best_code = s, tag, code
    return best_tag, best, history
