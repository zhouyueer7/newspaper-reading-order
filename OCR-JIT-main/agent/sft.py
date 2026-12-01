"""Teacher trajectories -> student training conversations (model-agnostic chat with tags for tools).

    python agent/sft.py traces_compact data/agent_sft.jsonl [--root-from /local/jit --root-to /cluster/jit]

A trajectory becomes system / user / assistant turns only:
  * an assistant tool call  -> assistant text  <tool_call>{"name": ..., "arguments": {...}}</tool_call>
  * a tool result           -> user text       <tool_response>...</tool_response>
  * zoom crops              -> images in that same user turn
so any Qwen VL chat template renders it, and the student runtime parses the same tags. A conversation is kept only
if every pass parsed and nothing was finally filtered: a refused or malformed teacher turn is not a lesson.
"""
import collections, glob, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from agent import protocol as P  # noqa: E402

TOOL_PROMPT = ("\n\nTOOLS. To call one, write exactly <tool_call>{\"name\": \"<tool>\", \"arguments\": {...}}</tool_call> "
               "and stop; the result comes back as <tool_response>...</tool_response>. Available: {names}.")


def convert(tr, remap):
    fix = (lambda p: p.replace(remap[0], remap[1])) if remap else (lambda p: p)
    msgs, out, images = tr['messages'], [], []
    tools_used = sorted({t['function']['name'] for m in msgs for t in m.get('tool_calls') or []})
    names = "lookup_abbreviation, lookup_titulus, lookup_term_of_art, zoom_line"
    pending = None   # tool responses waiting to be folded into one user turn
    for m in msgs:
        if m['role'] == 'system':
            out.append({"role": "system", "content": [{"type": "text", "text": m['content'] + TOOL_PROMPT.replace('{names}', names)}]})
        elif m['role'] == 'assistant':
            if m.get('finish') == 'content_filter':
                return None, images
            text = m['content'] or ''
            for t in m.get('tool_calls') or []:
                try:
                    args = json.loads(t['function']['arguments'] or '{}')
                except json.JSONDecodeError:
                    return None, images
                text += ('\n' if text else '') + '<tool_call>' + json.dumps(
                    {"name": t['function']['name'], "arguments": args}, ensure_ascii=False) + '</tool_call>'
            out.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        elif m['role'] == 'tool':
            pending = (pending or []) + [{"type": "text", "text": '<tool_response>' + m['content'] + '</tool_response>'}]
        elif m['role'] == 'user':
            parts = []
            for c in m['content']:
                if c.get('type') == 'image':
                    parts.append({"type": "image", "path": fix(c['path'])})
                    images.append(fix(c['path']))
                else:
                    parts.append({"type": "text", "text": c['text']})
            if pending:   # tool responses + the crops that follow them = one user turn
                parts = pending + [p for p in parts if p['type'] == 'image']
                pending = None
            out.append({"role": "user", "content": parts})
    if pending:
        out.append({"role": "user", "content": pending})
    return {"leaf": tr['leaf'], "region": tr['region'], "unit": tr.get('unit', tr['region']), "role": tr['role'],
            "tools_used": tools_used, "messages": out}, images


def ir_clean(tr):
    """True if the episode's PGIR fragment passes every IR guard (dsl/from_agent.py)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dsl'))
    import churroir as G
    import from_agent as FA
    return not G.validate(G.parse(G.dump(FA.fragment(tr))))


def main(src, dst, remap=None, ir_filter=False):
    """Two conversations per trace - the read turn and the (fresh-context) adjudication - each kept only if clean.
    A good read is a lesson even when its adjudication was filtered."""
    kept, dropped = collections.Counter(), collections.Counter()
    with open(dst, 'w') as f:
        for p in sorted(glob.glob(os.path.join(src, '*', '*.json'))):
            tr = json.load(open(p))
            if ir_filter and not any('_parse_error' in v for v in tr['parsed'].values()) and not ir_clean(tr):
                dropped['ir_guard'] += 1   # the read turn is still a lesson; its adjudication is not
                tr = dict(tr, messages_adj=None, parsed=dict(tr['parsed'], adjudicate={'_parse_error': 'IR guard'}))
            parts = [('read', [m for m in tr['messages']
                               if not (m['role'] == 'user' and isinstance(m['content'], list) and any(
                                   c.get('text', '').startswith('ADJUDICATION') for c in m['content']))])]
            if tr.get('messages_adj'):
                parts.append(('adjudicate', tr['messages_adj']))
            elif '_parse_error' not in tr['parsed'].get('adjudicate', {'_parse_error': 1}):
                # an in-context adjudication (first protocol) re-homed into the fresh-context format the student
                # runs: system + (image, checklist, work items, instruction), then the teacher's own adjudication turns
                k = next(i for i, m in enumerate(tr['messages']) if m['role'] == 'user' and isinstance(m['content'], list)
                         and any(c.get('text', '').startswith('ADJUDICATION') for c in m['content']))
                first = tr['messages'][1]
                img = [c for c in first['content'] if c.get('type') == 'image']
                head = [c for c in first['content'] if c.get('type') == 'text'][0]['text'].split('\n\n')[0]
                parts.append(('adjudicate', [tr['messages'][0], {"role": "user", "content": img + [
                    {"type": "text", "text": head + "\n\n" + P.worklist(tr['parsed']['read']) + "\n\n"
                                             + P.PASSES['adjudicate']}]}] + tr['messages'][k + 1:]))
            for task, msgs in parts:
                if '_parse_error' in tr['parsed'].get(task, {'_parse_error': 1}):
                    dropped[task] += 1
                    continue
                if task == 'read':   # the read conversation ends at the read answer
                    end = max(i for i, m in enumerate(msgs) if m['role'] == 'assistant' and not m.get('tool_calls'))
                    msgs = msgs[:end + 1]
                conv, _ = convert(dict(tr, messages=msgs), remap)
                if conv is None:
                    dropped[task] += 1
                    continue
                conv['task'] = task
                if task == 'adjudicate':
                    conv['final'] = P.apply_decisions(tr['parsed']['read'].get('diplomatic'),
                                                      tr['parsed']['adjudicate'].get('decisions'))[0]
                f.write(json.dumps(conv, ensure_ascii=False) + '\n')
                kept[task] += 1
    print(f'kept {dict(kept)}, dropped {dict(dropped)} -> {dst}')


if __name__ == '__main__':
    args = sys.argv[1:]
    remap = None
    if '--root-from' in args:
        i = args.index('--root-from')
        remap = (args[i + 1], args[args.index('--root-to') + 1])
    main(args[0], args[1], remap, ir_filter='--ir-filter' in args)
