"""Block contiguity, decomposed. For each human block (article/item):
  read?      >= 30% of its characters aligned (else: skipped - reported as coverage, not as a reading-order error)
  pieces     breaks on the block's main forward chain only: an insertion of other text, or a long (>= 10 char)
             part of the block placed elsewhere; short (< 10) off-chain matches are repeated phrases matched to the
             wrong copy and are ignored.
Reports: coverage (share of block chars in read blocks), order_in_read (length-weighted mean of 1/pieces over read
blocks), whole_in_read (share of read-block chars whose block is ONE piece), and the combined contiguity2
(= coverage-weighted: skipped blocks count 0)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'dsl'))
import eval_ecpo as EV, churroir as G  # noqa: E402
from break_types import runs_of, chain  # noqa: E402


def segments(gt, unit):
    """unit='zone': one segment per annotated zone (article/advert...); 'block': per title/body/byline block inside
    zones (a zone holding several dispatches may then be read in any dispatch order)."""
    if unit == 'zone':
        segs = [EV.han(''.join(l.text for bl in z.blocks for l in bl.lines)) for s in gt.pages for z in s.zones]
    else:
        segs = [EV.han(''.join(l.text for l in bl.lines)) for s in gt.pages for z in s.zones for bl in z.blocks]
    return [b for b in segs if len(b) >= 2]


def score(fold, text, unit='zone'):
    gt = G.parse(open(os.path.join(EV.GT_DIR, fold + '.cir'), encoding='utf-8').read())
    blocks = segments(gt, unit)
    p = EV.han(text); m = EV.align(''.join(blocks), p); pos = 0
    tot = rd = w = whole = 0.0
    for b in blocks:
        rs = runs_of([i for i in range(pos, pos + len(b)) if i in m], m)
        tot += len(b)
        if sum(map(len, rs)) / len(b) >= 0.3:
            ch = chain(rs, m); main = [rs[k] for k in sorted(ch)]
            pieces = 1 + sum(1 for a, c in zip(main, main[1:]) if m[c[0]] - m[a[-1]] > (c[0] - a[-1]) + 3 + (c[0] - a[-1]) // 2)
            pieces += sum(1 for k in range(len(rs)) if k not in ch and len(rs[k]) >= 10)
            rd += len(b); w += len(b) / pieces; whole += len(b) * (pieces == 1)
        pos += len(b)
    return {"coverage": rd / tot, "order_in_read": w / rd if rd else 0, "whole_in_read": whole / rd if rd else 0, "contiguity2": w / tot}


def summary(rows, unit='zone'):
    S = [score(f, t, unit) for f, t in rows]
    return {k: round(sum(s[k] for s in S) / len(S), 3) for k in S[0]}


if __name__ == '__main__':
    import argparse
    sets = {
        'Claude agent': [(j['fold'], '\n'.join(c['answer'] for c in j['calls'] if c['step'] == 'read')) for j in map(json.loads, open('preds/ecpo/agent_test.jsonl'))],
        'Claude layout + open reader (cl_e2rd)': None, 'fully open (e2 two-level)': [(j['fold'], '\n'.join(z['text'] for z in j['zones'])) for j in map(json.loads, open('preds/ecpo/eng/e2_test.jsonl'))],
        'open start (c0-like, taught8b_v2r7)': [(j['fold'], j['text']) for j in map(json.loads, open('preds/ecpo/eng/taught8b_v2r7_test.jsonl'))],
    }
    p = 'preds/ecpo/eng/cl_e2rd_test.jsonl'
    sets['Claude layout + open reader (cl_e2rd)'] = [(j['fold'], '\n'.join(z['text'] for z in j['zones'])) for j in map(json.loads, open(p))] if os.path.exists(p) else []
    for k, rows in sets.items():
        if rows:
            for unit in ('zone', 'block'):
                print(f'{k:40s} {unit:5s}', summary(rows, unit), flush=True)
