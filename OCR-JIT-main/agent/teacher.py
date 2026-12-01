"""Record teacher (Opus 5.5) trajectories of the reading + adjudication agent, one episode per region.

    LITELLM_KEY=... JIT_REPO=<repo> python agent/teacher.py p_00058,p_00059 --budget 40 --jobs 4

Writes traces/<leaf>/<region>.json: the full conversation (system, user turns, assistant turns with tool calls,
tool results; images as file paths), the parsed JSON of every pass, token usage and dollar cost. Resumable;
refuses to start a region once the run's spend reaches --budget.
"""
import argparse, base64, concurrent.futures as cf, io, json, os, sys, threading, time, urllib.request

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import common as C  # noqa: E402
from agent import protocol as P  # noqa: E402

URL = 'https://azureopenai.genie.stanford.edu/v1/chat/completions'
MODEL = 'claude-opus-5-5'
PRICE = (4e-6, 2e-5)   # $/token in, out (proxy model info)
PRICES = {  # $/token in, out, from the proxy's /model/info (2026-10-15)
    'claude-opus-5-5': (4e-6, 2e-5), 'claude-opus-5': (5e-6, 2.5e-5), 'claude-sonnet-5': (2e-6, 1e-5),
    'claude-haiku-4-5': (1e-6, 5e-6), 'gemini-3.8-flash': (7.5e-7, 3.75e-6), 'gemini-3.5-flash-lite': (3e-7, 2.5e-6),
    'gpt-5-mini': (2.5e-7, 2e-6), 'gpt-5-nano': (5e-8, 4e-7), 'DeepSeek-V4.1-Flash': (3e-7, 1.2e-6)}


def cost(usage, model=MODEL):
    """$ of one call; cached prompt tokens at 10% (Anthropic prompt caching), only for Claude models."""
    pi, po = PRICES.get(model, PRICE)
    u = usage or {}
    cached = u.get('cache_read_input_tokens', 0) if model.startswith('claude') else 0
    return (u.get('prompt_tokens', 0) - cached) * pi + cached * pi * 0.1 + u.get('completion_tokens', 0) * po
OUT = os.path.join(C.HERE, 'traces')
SEAT = os.path.join(C.HERE, 'preds', 'churro_native_all.jsonl')
MAX_TOOL_ROUNDS = 12
LOCK = threading.Lock()


def b64(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def wire(messages):
    """Recorded messages (images as paths) -> API messages (images inline). The system prompt and the first user
    turn (image + checklist) are identical on every call of an episode: marked for prompt caching."""
    out = []
    for i, m in enumerate(messages):
        m = dict(m)
        if isinstance(m.get('content'), list):
            m['content'] = [{"type": "image_url", "image_url": {"url": b64(Image.open(c['path']).convert('RGB'))}}
                            if c.get('type') == 'image' else c for c in m['content']]
        if i == 0:
            m['content'] = [{"type": "text", "text": m['content'], "cache_control": {"type": "ephemeral"}}]
        elif i == 1:
            m['content'] = m['content'][:-1] + [dict(m['content'][-1], cache_control={"type": "ephemeral"})]
        out.append(m)
    return out


FALLBACK = 'claude-opus-5'


def call(messages, tools, model=MODEL):
    """One completion. A content_filter stop (the provider's output filter, which fires on some verbatim
    transcriptions of this public-domain text) is resampled after a pause; if every retry is filtered the filtered
    answer comes back and the episode records it (sft.py drops such episodes)."""
    d = _call(messages, tools, model)
    tries = 0
    # The filter's pass rate swings over minutes (requests are routed to different backends), so a filtered call
    # is resampled after a pause: up to 5 more times on the same model, then twice on the sibling model.
    while d['choices'][0].get('finish_reason') == 'content_filter' and tries < 7:
        tries += 1
        time.sleep(30 + 15 * tries)
        d2 = _call(messages, tools, model if tries <= 5 else FALLBACK)
        d2['usage'] = {k: (d.get('usage') or {}).get(k, 0) + (d2.get('usage') or {}).get(k, 0)
                       for k in ('prompt_tokens', 'completion_tokens', 'cache_read_input_tokens')}
        d2['_fallback'] = tries > 5
        d2['_retries'] = tries
        d = d2
    return d


MAX_OUT = 6000


def _call(messages, tools, model):
    body = {"model": model, "messages": wire(messages)}
    if model.startswith('gpt'):
        body["max_completion_tokens"] = MAX_OUT   # GPT-5.x on the proxy rejects max_tokens
    else:
        body["max_tokens"] = MAX_OUT
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['LITELLM_KEY']}",
                                          "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            return json.load(urllib.request.urlopen(req, timeout=900))
        except Exception as e:  # noqa: BLE001 - rate limits, transient proxy errors
            err = e
            time.sleep(15 * 2 ** attempt)
    raise RuntimeError(f'proxy failed: {err}')


def converse(msgs, tools, img, ck, outdir, tag, usage, n_zoom):
    """Run one conversation to its final answer: model turns, tool calls executed, zoom crops saved and shown."""
    for _ in range(MAX_TOOL_ROUNDS):
        d = call(msgs, tools)
        us = d.get('usage') or {}
        usage[0] += us.get('prompt_tokens', 0) - (us.get('cache_read_input_tokens') or 0)
        usage[1] += us.get('completion_tokens', 0)
        usage[2] += us.get('cache_read_input_tokens') or 0
        m = d['choices'][0]['message']
        am = {"role": "assistant", "content": m.get('content') or "",
              "finish": d['choices'][0].get('finish_reason'), "fallback": bool(d.get('_fallback')),
              "retries": d.get('_retries', 0)}
        if m.get('tool_calls'):
            am["tool_calls"] = [{"id": t['id'], "type": "function",
                                 "function": {"name": t['function']['name'],
                                              "arguments": t['function']['arguments']}} for t in m['tool_calls']]
        msgs.append(am)
        if not m.get('tool_calls'):
            break
        images = []
        for t in am["tool_calls"]:
            try:
                args = json.loads(t['function']['arguments'] or '{}')
            except json.JSONDecodeError:
                args = {}
            res, im = P.run_tool(t['function']['name'], args, img, ck)
            msgs.append({"role": "tool", "tool_call_id": t['id'], "content": res})
            if im is not None:
                n_zoom[0] += 1
                path = os.path.join(outdir, f"{tag}__zoom{n_zoom[0]}.png")
                im.save(path)
                images.append({"type": "image", "path": path})
        if images:  # tool results carry text only on the wire; the crops follow as a user turn
            msgs.append({"role": "user", "content": images + [{"type": "text", "text": "(zoom_line crops, in call order)"}]})
    try:
        return P.parse_json(msgs[-1]['content'])
    except Exception as e:  # noqa: BLE001 - recorded, not fatal: a malformed pass is data too
        return {"_parse_error": str(e)}


def header(rec, u):
    return (f"Region {rec['region']} of leaf {rec['leaf']} (role recorded: {rec['role']})" if u['unit'] == rec['region']
            else f"Lines {u['first_line']}-{u['first_line'] + len(u['ck']['lines']) - 1} of the {u['of']}-line region "
                 f"{rec['region']} of leaf {rec['leaf']} (role recorded: {rec['role']}), numbered here from 1")


def adjudication(rec, u, unit_img, read, outdir, usage, n_zoom):
    """Turn 2 as its OWN conversation: image, checklist, the work items - not the read turn's transcription (whose
    presence in context is what got the adjudication answers filtered)."""
    msgs = [{"role": "system", "content": P.SYSTEM},
            {"role": "user", "content": [
                {"type": "image", "path": unit_img},
                {"type": "text", "text": header(rec, u) + ".\n" + P.checklist_text(u['unit'], u['ck'], u['img'].size)
                                         + "\n\n" + P.worklist(read) + "\n\n" + P.PASSES['adjudicate']}]}]
    parsed = converse(msgs, P.tool_specs(P.TOOLS_FOR['adjudicate']), u['img'], u['ck'], outdir,
                      u['unit'] + '__adj', usage, n_zoom)
    return msgs, parsed


def episode(rec, u, seat_text, outdir, compact=False):
    img, ck = u['img'], u['ck']
    os.makedirs(outdir, exist_ok=True)
    unit_img = os.path.join(outdir, f"{u['unit']}__unit.png")
    img.save(unit_img)
    msgs = [{"role": "system", "content": P.SYSTEM},
            {"role": "user", "content": [
                {"type": "image", "path": unit_img},
                {"type": "text", "text": header(rec, u) + ".\n" + P.checklist_text(u['unit'], ck, img.size) + "\n\n"
                                         + (P.PASSES['read'].replace('{second_seat}', seat_text) if compact
                                            else P.PASSES['marks'])}]}]
    parsed, usage, n_zoom = {}, [0, 0, 0], [0]
    msgs_adj = None
    if compact:
        parsed['read'] = converse(msgs, P.tool_specs(P.TOOLS_FOR['read']), img, ck, outdir, u['unit'], usage, n_zoom)
        if '_parse_error' not in parsed['read']:
            msgs_adj, parsed['adjudicate'] = adjudication(rec, u, unit_img, parsed['read'], outdir, usage, n_zoom)
        else:
            parsed['adjudicate'] = {"_parse_error": "read turn failed"}
    else:
        for i, name in enumerate(P.ORDER):
            if i:
                text = P.PASSES[name].replace('{second_seat}', seat_text) if name == 'diff' else P.PASSES[name]
                msgs.append({"role": "user", "content": [{"type": "text", "text": text}]})
            parsed[name] = converse(msgs, P.tool_specs(P.TOOLS_FOR[name]), img, ck, outdir, u['unit'], usage, n_zoom)
    cost = usage[0] * PRICE[0] + usage[1] * PRICE[1] + usage[2] * PRICE[0] * 0.1   # cache reads at 10%
    return {"leaf": rec['leaf'], "region": rec['region'], "unit": u['unit'], "first_line": u['first_line'],
            "role": rec['role'], "model": MODEL, "messages": msgs, "messages_adj": msgs_adj,
            "parsed": parsed, "usage": usage, "usd": round(cost, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('leaves')
    ap.add_argument('--budget', type=float, required=True, help='stop starting regions past this many dollars')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--compact', action='store_true', help='passes 1-4 in one turn, then adjudication')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--limit', type=int, default=0, help='first N units only (smoke tests)')
    ap.add_argument('--only', help='file of leaf/unit lines: run just these units (re-running filtered traces)')
    ap.add_argument('--repair', action='store_true',
                    help='redo only the adjudication of existing traces whose read turn parsed and adjudication did not')
    ap.add_argument('--text-every', type=int, default=1,
                    help='keep every Nth band of text-column regions (they are near the floor for the student, and '
                         'the most filter-prone and expensive units for the teacher)')
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)   # never relative: tool calls chdir (serialised, but paths must not depend on cwd)
    seat = {(j['leaf'], j['region']): j['pred'] for j in map(json.loads, open(SEAT))}
    recs = [r for r in C.load(set(a.leaves.split(','))) if not r.get('new_page')]
    spent = [sum(json.load(open(os.path.join(dp, f)))['usd'] for dp, _, fs in os.walk(a.out) for f in fs
                 if f.endswith('.json'))] if os.path.isdir(a.out) else [0.0]

    def one(job):
        rec, u = job
        path = os.path.join(a.out, rec['leaf'], f"{u['unit']}.json")
        if a.repair:
            if not os.path.exists(path):
                return None
            tr = json.load(open(path))
            if '_parse_error' in tr['parsed'].get('read', {}) or '_parse_error' not in tr['parsed'].get('adjudicate', {}):
                return None
            with LOCK:
                if spent[0] >= a.budget:
                    return f"{rec['leaf']}/{u['unit']} skipped: budget ${a.budget} reached"
            usage, n_zoom = [0, 0, 0], [100]
            unit_img = os.path.join(a.out, rec['leaf'], f"{u['unit']}__unit.png")
            if not os.path.exists(unit_img):
                u['img'].save(unit_img)
            tr['messages_adj'], tr['parsed']['adjudicate'] = adjudication(
                rec, u, unit_img, tr['parsed']['read'], os.path.join(a.out, rec['leaf']), usage, n_zoom)
            # the old in-context adjudication turn is dropped from the read conversation
            k = next((i for i, m in enumerate(tr['messages']) if m['role'] == 'user' and isinstance(m['content'], list)
                      and any(c.get('text', '').startswith('ADJUDICATION') for c in m['content'])), None)
            if k is not None:
                tr['messages'] = tr['messages'][:k]
            add = usage[0] * PRICE[0] + usage[1] * PRICE[1] + usage[2] * PRICE[0] * 0.1
            tr['usd'] = round(tr['usd'] + add, 4)
            tr['protocol'] = 'compact-fresh-adj'
            json.dump(tr, open(path, 'w'), ensure_ascii=False, indent=1)
            with LOCK:
                spent[0] += add
            ok = '_parse_error' not in tr['parsed']['adjudicate']
            return f"repair {rec['leaf']}/{u['unit']} +${add:.3f} total ${spent[0]:.2f} ok={ok}"
        if os.path.exists(path):
            return None
        with LOCK:
            if spent[0] >= a.budget:
                return f"{rec['leaf']}/{u['unit']} skipped: budget ${a.budget} reached"
        lines = (seat.get((rec['leaf'], rec['region'])) or '').split('\n')
        if u['unit'] != rec['region'] and lines:   # the second seat has no line geometry: its lines in proportion
            k = len(lines) / max(1, u['of'])
            lo = max(0, int((u['first_line'] - 1) * k) - 1)
            hi = min(len(lines), int((u['first_line'] - 1 + len(u['ck']['lines'])) * k) + 1)
            lines = lines[lo:hi]
        seat_text = '\n'.join(f'  {l}' for l in lines if l.strip()) or '  (no reading)'
        tr = episode(rec, u, seat_text, os.path.join(a.out, rec['leaf']), compact=a.compact)
        tr['protocol'] = 'compact-fresh-adj' if a.compact else 'five-turn'
        json.dump(tr, open(path, 'w'), ensure_ascii=False, indent=1)
        with LOCK:
            spent[0] += tr['usd']
        errs = [k for k, v in tr['parsed'].items() if '_parse_error' in v]
        filt = sum(m.get('finish') == 'content_filter' for m in tr['messages'] if m['role'] == 'assistant')
        return f"{rec['leaf']}/{u['unit']} ${tr['usd']:.3f} total ${spent[0]:.2f} parse_errors={errs} filtered={filt}"

    jobs = []
    for rec in recs:
        img = Image.open(rec['image']).convert('RGB')
        us = P.units(rec, img, P.checklist(rec))
        if rec['role'] == 'text-column' and a.text_every > 1:
            us = us[::a.text_every]
        jobs += [(rec, u) for u in us]
    if a.only:
        keep = {l.strip() for l in open(a.only) if l.strip()}
        jobs = [(r, u) for r, u in jobs if f"{r['leaf']}/{u['unit']}" in keep]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f'{len(recs)} regions -> {len(jobs)} units', flush=True)

    print(f'already spent ${spent[0]:.2f}', flush=True)
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for msg in ex.map(one, jobs):
            if msg:
                print(msg, flush=True)


if __name__ == '__main__':
    main()
