"""Generic pipeline traces: what every step of every item took in and gave out, plus generic metadata.

A trace file is JSONL, one record per item:
  {"item": id, "score": float in [0,1] (higher is better), "steps": [
       {"step": name, "unit": sub-unit id or null,
        "input":  {"text": ... | "image": path | "image_ref": {...}},
        "output": {"text": ...} | {"items": [...]},
        "meta":   {...}} , ...]}
Generic metadata is derived automatically (input image width/height, input/output text length, whether an output hit
a length cap); a task may add its own fields, but nothing here is task-specific.
Where the reference output has parts (segments: articles, fields, rows...), `segment_meta` adds to each unit which
reference segments its output matches, in order (ref_pieces = [[segment, chars], ...]), how many distinct segments
(ref_segments) and how often the output switches between segments (ref_switches).
"""
import json


def auto_meta(inp, out, extra=None):
    m = dict(extra or {})
    if isinstance(inp.get('size'), (list, tuple)):
        m['in_w'], m['in_h'] = inp['size']
    if 'text' in inp:
        m['in_chars'] = len(inp['text'] or '')
    if 'text' in out:
        m['out_chars'] = len(out['text'] or '')
        lines = [l for l in (out['text'] or '').split('\n') if l.strip()]
        m['out_lines'] = len(lines)
        m['out_distinct_line_share'] = round(len(set(lines)) / max(1, len(lines)), 3)
    if 'items' in out:
        m['out_items'] = len(out['items'])
    return m


def segment_meta(unit_texts, ref_segments, align, min_run=4):
    """unit_texts: the normalised output of each unit, in pipeline order (their concatenation is the item output);
    ref_segments: the normalised reference split into its parts; align(ref, out) -> {ref position: out position}.
    Returns one dict per unit (runs shorter than min_run characters are ignored as noise)."""
    ref = ''.join(ref_segments)
    seg = [k for k, s in enumerate(ref_segments) for _ in s]
    inv = {j: seg[i] for i, j in align(ref, ''.join(unit_texts)).items()}
    out, c = [], 0
    for t in unit_texts:
        runs, prev, n = [], None, 0
        for x in [inv.get(j) for j in range(c, c + len(t))] + ['END']:
            if x is None:
                continue
            if x == prev:
                n += 1
            else:
                if prev is not None and n >= min_run:
                    if runs and runs[-1][0] == prev:
                        runs[-1][1] += n
                    else:
                        runs.append([prev, n])
                prev, n = x, 1
        c += len(t)
        out.append({"ref_pieces": runs[:30], "ref_segments": len({r[0] for r in runs}), "ref_switches": max(0, len(runs) - 1)})
    return out


def write(path, records):
    with open(path, 'w') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def read(path):
    return [json.loads(l) for l in open(path)]
