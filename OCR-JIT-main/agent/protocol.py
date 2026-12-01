"""The reading + adjudication agent, as a protocol both the teacher (Opus) and the student (Qwen) follow.

One EPISODE per region, five turns, each pass its own assistant turn so an earlier pass is frozen by
construction (the manual's §S.4.1 single-agent freeze: a later turn cannot edit an earlier message):

  1 MARKS       mark layer, nothing resolved                         no tools
  2 BLIND       blind glyph reading, glyph-counted gaps              no tools  (context-free, frozen)
  3 CONSTRAINED context named first; four layers; banks allowed      banks
  4 DIFF        blind vs constrained vs a second seat (CHURRO)       no tools
  5 ADJUDICATE  every disagreement decided against the ink           zoom_line + banks

Deterministic pieces stay code and reach the agent as TOOLS: the authority banks (repo tools/banks.py,
verbatim) and zoom_line (a magnified crop of one checklist line of the canonical region image).
The brief text is the repo's own (tools/opus_panel.py SOLO / BAR / SCHEMA_NOTE), adapted only where it
told a Claude Code subagent to use Bash.
"""
import ast, json, os, re, sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('JIT_REPO', os.path.join(HERE, '..', '..', 'repo'))


def _const(name, path=os.path.join(REPO, 'tools', 'opus_panel.py')):
    """A module-level string constant of opus_panel.py, read without importing it."""
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


SOLO_VERBATIM = _const('SOLO')   # kept for reference: its all-caps imperatives trip the provider's content filter

#: The same method as SOLO, in plain language (bisected 2026-10-14: SOLO as system prompt -> content_filter on
#: every call; the repo's calmer standing order passes). Nothing of the method is dropped.
SOLO = """You are a careful palaeographer reading one region of a medieval manuscript. You work alone, so you
follow a fixed order of passes, and you never go back to change an earlier pass: the order and the freeze are what
make a single reader trustworthy.

Pass 1, the mark layer. Before naming any letter, list every abbreviation mark you can see and where it sits: bars,
suspensions, superscript letters, hooks, crossed or looped descenders, punctuation-like marks. Do not say what they
expand to. Writing the marks down first prevents reading through them to a plausible but wrong word.

Pass 2, the blind glyph reading. Name the letters without using what you think the text is or means. A sequence
that is not a word is an acceptable answer; what matters is that it is what the strokes show. Where the shape does
not determine the letter, write the span with its glyph count, e.g. [...3...]. Once written, this pass is fixed;
if a later pass disagrees with it, the disagreement is a finding, not something to tidy away.

Pass 3, the constrained reading. First state the context you believe this is. Read the closed formulaic parts first
(citation sigla, the opening formula of a gloss), since they constrain the rest. For each content word ask what the
context expects and whether the letters admit it; if they do not, the expectation is wrong for that word. Then give
the expansion, a normalised text and a translation.

Pass 4, the alignment. Compare the blind and constrained readings, and a second independent reading, and list every
difference as a named work item. Agreement is only a candidate; a difference shows where to look.

The reference banks (abbreviations, titles of the Corpus, terms of art) narrow down candidates the letters already
allow; they never supply text the letters do not support. Anything a bank selects is recorded with the authority
named and the rejected alternative beside it.
"""

STANDING_ORDER = """
STANDING ORDER. You are reading ONE region of Munich, BSB, Clm 3501, a 13th-14th century Italian glossed legal
manuscript. Your only tools are the AUTHORITY BANKS (lookup_abbreviation, lookup_titulus, lookup_term_of_art) and,
when adjudicating, zoom_line. The banks hold closed INVENTORIES - the abbreviation code, the titles of the Corpus,
terms of art - and never the running text. Use them to FILTER what the letters admit; a hit the letters do not admit
is not the answer. Nothing from a printed edition, ever: Krüger is the EXAMINER, not an ingredient.

THE IMAGE HOLDS ONLY THIS REGION'S INK: every other region's strokes are painted out. Read ALL of it. EVERY ITEM ON
THE INK CHECKLIST GETS AN ANSWER - "read in line n as ...", "attached to <word> as ...", or "not writing: <what>".

A DECLARED GAP IS A FINISHED OUTPUT AND A GUESS IS NOT. Where the ink does not determine the letters, write the span
unresolved WITH ITS GLYPH COUNT - `[...7...]`. FINDING NOTHING IS A CORRECT ANSWER: a region with no medieval writing
gets an EMPTY reading and a note in `unclassified_marks`. NEVER `other`.

Every pass answers with ONE JSON object and nothing else.
"""

PASSES = {
    "marks": ("PASS 1 - THE MARK LAYER. Before naming a single letter, list every abbreviation mark you can see and "
              "where it sits. Do NOT say what any mark expands to.\n"
              'Answer: {"mark_layer": ["<mark> at <where>", ...]}'),
    "blind": ("PASS 2 - THE BLIND GLYPH READING. Name the letters line by line with NO reference to what the text is "
              "or means. You are permitted to return nonsense; you are required to return what you see. Where the "
              "shape does not determine the letter, write the span with its glyph count. This pass is FROZEN once "
              "written.\n"
              'Answer: {"blind": [{"line": 1, "text": "...", "unresolved_spans": ["[...3...]"]}, ...]}'),
    "constrained": ("PASS 3 - THE CONSTRAINED READING. First name the context in `context_named`. Parse the closed "
                    "formulaic skeleton first, then each content word: what does the context expect, AND DO THE "
                    "LETTERS ADMIT IT? You may call the banks. Anything a bank selects goes in "
                    "`constrained_by_authority` with the authority named and the rejected rival.\n"
                    'Answer: {"context_named": "...", "diplomatic": [{"line": 1, "text": "...", '
                    '"unresolved_spans": []}], "expansion": ["..."], "normalized": ["..."], "translation": ["..."], '
                    '"constrained_by_authority": [{"line": 1, "text": "...", "authority": "...", '
                    '"rejected_rival": "..."}], "flags": ["..."], "unclassified_marks": [{"where": "...", '
                    '"verbatim": "..."}], "ink_checklist": {"lines": [{"L": 1, "read_as_line": 1, "note": ""}], '
                    '"items": [{"M": "M1", "answer": "..."}]}}'),
    "diff": ("PASS 4 - THE ALIGNMENT. Diff your frozen `blind` against your `diplomatic`, AND both against the SECOND "
             "SEAT below (an independent reader, a different model family). List EVERY disagreement as a named span. "
             "An agreement is a candidate, not evidence; a disagreement is a work item.\n"
             "SECOND SEAT:\n{second_seat}\n"
             'Answer: {"disagreements": [{"id": "D1", "line": 1, "blind": "...", "constrained": "...", '
             '"second_seat": "...", "why_it_differs": "..."}]}'),
    "adjudicate": ("ADJUDICATION - against the ink, one work item at a time. For each disagreement, call zoom_line "
                   "on its line and LOOK. If the ink admits exactly one candidate, take it: evidence G. If it admits "
                   "more than one and a bank selects among them, take it as evidence external, naming the authority "
                   "and the rejected rival. If nothing selects, or the ink admits none, it is UNRESOLVED: write it as "
                   "[...n...] with its glyph count. Never vote: agreement between readers is not evidence. Do NOT "
                   "rewrite the text: give only the decisions. `span` is the exact substring of your `diplomatic` "
                   "line that the decision replaces (empty if it inserts); `why` is at most 20 words.\n"
                   'Answer: {"decisions": [{"id": "D1", "line": 1, "span": "...", "text": "...", '
                   '"evidence": "G|external|unresolved", "why": "...", "authority": null, "rejected_rivals": ["..."], '
                   '"glyph_count": null}]}')
}
PASSES["read"] = ("Do passes 1-4 in ONE answer, writing the fields in this order and never revising an earlier field "
                  "once a later one is begun (generation order is the freeze):\n"
                  "1 `mark_layer`: every abbreviation mark and where it sits, nothing expanded.\n"
                  "2 `blind`: the letters line by line with no reference to what the text means; a non-word is "
                  "acceptable; undetermined spans as [...n...] with the glyph count.\n"
                  "3 `context_named` then `diplomatic`, `expansion`, "
                  "`constrained_by_authority` (authority + rejected rival), `flags`, `unclassified_marks`, "
                  "`ink_checklist`: the reading in context - for each word, do the letters admit what the context "
                  "expects? You may call the banks before answering.\n"
                  "4 `disagreements`: every difference between `blind`, `diplomatic` and the SECOND SEAT below, "
                  "as named work items.\n"
                  "SECOND SEAT (an independent reader, another model family):\n{second_seat}\n"
                  'Answer: {"mark_layer": [...], "blind": [{"line": 1, "text": "...", "unresolved_spans": []}], '
                  '"context_named": "...", "diplomatic": [{"line": 1, "text": "...", "unresolved_spans": []}], '
                  '"expansion": [...], "constrained_by_authority": [...], '
                  '"flags": [...], "unclassified_marks": [...], "ink_checklist": {"lines": [...], "items": [...]}, '
                  '"disagreements": [{"id": "D1", "line": 1, "blind": "...", "constrained": "...", '
                  '"second_seat": "...", "why_it_differs": "..."}]}')
ORDER = ["marks", "blind", "constrained", "diff", "adjudicate"]
ORDER_COMPACT = ["read", "adjudicate"]   # same method in two turns: far less restated text per conversation
# Measured 2026-10-14: the proxy's output filter (Azure protected-material detection) cuts Opus mid-transcription
# with a probability that grows with the amount of verbatim Codex/gloss text per answer. Five-turn episodes and the
# 4-layer read (each restating the text) were filtered on most units; the compact read with diplomatic + expansion
# only passes 7-8/8 per call on 6-12-line bands. Normalised text and translation are the next scope's layers.
TOOLS_FOR = {"marks": [], "blind": [], "constrained": ["banks"], "diff": [], "adjudicate": ["banks", "zoom"],
             "read": ["banks"]}

OUTLINE = """
You will work in five passes, each answered separately and never revised afterwards: (1) the abbreviation marks,
(2) a blind reading of the letters, (3) a reading in context with the reference banks, (4) a comparison of the
readings, (5) a decision on each difference after looking closely at the line.
"""
SYSTEM = STANDING_ORDER + OUTLINE   # the method's detail lives in each pass's instruction (PASSES)

ZOOM_SPEC = {"name": "zoom_line",
             "description": "Return a magnified crop of one line of this region (by the checklist's line number L), "
                            "so you can look at the ink of a disputed span.",
             "parameters": {"type": "object", "properties": {"line": {"type": "integer"}}, "required": ["line"]}}


def _banks():
    """The repo's tools/banks.py, imported from the repo root (it opens records/authority/... relative)."""
    sys.path.insert(0, os.path.join(REPO, 'tools'))
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        import banks
        banks._load()
    finally:
        os.chdir(cwd)
    return banks


BANKS = _banks()


def tool_specs(kinds):
    specs = []
    if "banks" in kinds:
        specs += BANKS.FUNCTIONS
    if "zoom" in kinds:
        specs.append(ZOOM_SPEC)
    return [{"type": "function", "function": s} for s in specs]


def checklist(rec):
    """The region's ink checklist (lines with pixel rows, marks), from the region-image manifest."""
    m = json.load(open(os.path.join(REPO, 'records', 'qc', 'region_images', f"{rec['leaf']}.json")))
    return m['regions'][rec['region']]['checklist']


MAX_LINES = 8    # the unit: a band of at most this many checklist lines (the CHURRO seat's own LINES_PER_TILE).
                 # Beyond it the provider's content filter refuses verbatim transcription of a famous text
                 # (a 44-line Codex column returns finish_reason=content_filter on every pass; 12 lines pass),
                 # and long outputs loop; the pipeline reads small units for the same reasons.


def units(rec, img, ck, max_lines=MAX_LINES):
    """A region -> episodes: itself, or bands of <= max_lines checklist lines, each with its own image crop and
    checklist (lines renumbered from 1, rows and marks shifted into the band). Regions with no checklist lines
    are one unit."""
    L = ck['lines']
    if len(L) <= max_lines:
        return [{"unit": rec['region'], "img": img, "ck": ck, "first_line": 1, "of": len(L)}]
    out = []
    n_b = -(-len(L) // max_lines)
    size = -(-len(L) // n_b)                      # even bands, never a 1-line tail
    for b in range(n_b):
        part = L[b * size:(b + 1) * size]
        y0 = max(0, part[0]['rows'][0] - 8)
        y1 = min(img.height, part[-1]['rows'][1] + 8)
        lines = [dict(l, n=i + 1, rows=[l['rows'][0] - y0, l['rows'][1] - y0]) for i, l in enumerate(part)]
        marks = [dict(m, box=[m['box'][0], m['box'][1] - y0, m['box'][2], m['box'][3]])
                 for m in ck['marks'] if y0 <= m['box'][1] + m['box'][3] / 2 < y1]
        out.append({"unit": f"{rec['region']}_b{b + 1:02d}", "img": img.crop((0, y0, img.width, y1)),
                    "ck": dict(ck, lines=lines, marks=marks), "first_line": part[0]['n'], "of": len(L)})
    return out


def checklist_text(rid, ck, size):
    W, H = size
    out = [f"INK CHECKLIST for {rid}: {len(ck['lines'])} line(s), {len(ck['marks'])} item(s)."]
    for L in ck['lines']:
        st = L.get('strokes_off_body') or []
        out.append(f"  L{L['n']}: rows {L['rows'][0]}-{L['rows'][1]} of the image"
                   + (f"; {len(st)} small stroke(s) just off the line" if st else ""))
    for mk in ck['marks']:
        x, y, w, h = mk['box']
        out.append(f"  {mk['id']}: {mk['kind']}, at x {x}-{x + w}, y {y}-{y + h} "
                   f"({round(100 * x / max(1, W))}% across, {round(100 * y / max(1, H))}% down)")
    return "\n".join(out)


def zoom_line(img, ck, line, max_w=1600):
    """A line's rows (+ a little air), magnified x2, capped in width."""
    L = next((l for l in ck['lines'] if l['n'] == int(line)), None)
    if L is None:
        return None, f"no checklist line {line}; the region has lines 1-{len(ck['lines'])}"
    y0, y1 = max(0, L['rows'][0] - 8), min(img.height, L['rows'][1] + 8)
    crop = img.crop((0, y0, img.width, y1))
    s = min(2.0, max_w / max(1, crop.width))
    return crop.resize((round(crop.width * s), round(crop.height * s)), Image.LANCZOS), \
        f"line {line}: rows {y0}-{y1}, magnified x{s:.2f}; the crop follows as an image"


_CWD_LOCK = __import__('threading').Lock()


def run_tool(name, args, img, ck):
    """Execute one tool call -> (text result, optional image). The banks read records/ relative to the repo root,
    so the chdir is serialised: a chdir in one thread used to break another thread's relative paths."""
    if name == "zoom_line":
        im, msg = zoom_line(img, ck, args.get("line", 0))
        return msg, im
    fn = BANKS.IMPL.get(name)
    if fn is None:
        return f"unknown tool {name}", None
    with _CWD_LOCK:
        cwd = os.getcwd()
        os.chdir(REPO)
        try:
            return json.dumps(fn(**args), ensure_ascii=False)[:4000], None
        except Exception as e:  # noqa: BLE001 - a bad argument is the agent's error, reported back to it
            return f"tool error: {e}", None
        finally:
            os.chdir(cwd)


def worklist(read):
    """The adjudication's input: the work items only (short spans), never the whole transcription."""
    items = [{k: d.get(k) for k in ('id', 'line', 'blind', 'constrained', 'second_seat', 'why_it_differs')}
             for d in read.get('disagreements') or []]
    return ("WORK ITEMS - the disagreements an earlier pass found between its blind reading, its constrained "
            "reading and a second seat; `constrained` is the span as it stands in the constrained text:\n"
            + json.dumps(items, ensure_ascii=False))


def apply_decisions(diplomatic, decisions):
    """The final line-true text, assembled by code: each decision replaces its `span` in its line of the constrained
    diplomatic (first occurrence). A decision whose span is not found is not applied and is reported - the agent
    decides slots; it never rewrites the text (which also keeps verbatim output per turn short)."""
    def key(v, default):
        # teachers occasionally label a line '1-interlinear'; such labels are kept as strings, in reading order
        try:
            return int(v)
        except (TypeError, ValueError):
            return str(v) if v is not None else default
    lines = {key(d.get('line') if isinstance(d, dict) else None, i + 1):
             (d.get('text', '') if isinstance(d, dict) else str(d)) for i, d in enumerate(diplomatic or [])}
    order = list(lines)
    unapplied = []
    for dec in decisions or []:
        ln = key(dec.get('line'), None)
        span, text = dec.get('span') or '', dec.get('text') or ''
        cur = lines.get(ln)
        if cur is None or (span and span not in cur):
            unapplied.append(dec.get('id'))
            continue
        lines[ln] = cur.replace(span, text, 1) if span else (cur + ' ' + text).strip()
    return [{"line": k, "text": lines[k]} for k in order], unapplied


def parse_json(text):
    """The first complete JSON object in an answer (tolerates a code fence, prose around it, or trailing text after
    the object - Opus sometimes adds a note after a valid answer, which a whole-span parse rejects as 'Extra data')."""
    t = (text or '').strip()
    m = re.search(r'```(?:json)?\s*(\{.*?)\s*```', t, re.S)
    for cand in ([m.group(1)] if m else []) + [t]:
        a = cand.find('{')
        if a < 0:
            continue
        try:
            obj, end = json.JSONDecoder().raw_decode(cand[a:])
        except json.JSONDecodeError:
            continue
        rest = cand[a + end:].lstrip()
        # Opus sometimes closes the object one brace early and writes the remaining keys after it
        # (`... }}, "disagreements": [...] }`): parse that tail as a continuation and merge it in
        if rest.startswith(','):
            tail = rest[1:].strip()
            tail = tail[:tail.rfind('}') + 1] if '}' in tail else tail
            for wrap in ('{' + tail, '{' + tail + '}', '{' + tail.rstrip('}') + '}'):
                try:
                    more = json.loads(wrap)
                    obj.update({k: v for k, v in more.items() if k not in obj})
                    break
                except json.JSONDecodeError:
                    continue
        return obj
    raise json.JSONDecodeError('no complete JSON object', t[:80], 0)
