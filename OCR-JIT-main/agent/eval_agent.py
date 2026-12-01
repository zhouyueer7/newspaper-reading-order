"""Score agent runs (teacher traces or student runs) against a reference run, unit by unit.

    python agent/eval_agent.py --ref traces_compact preds/agent_K8 [more runs...]

Per run: validity (both turns parsed), agreement with the reference on the blind, constrained and FINAL text
(skeleton CER), adjudication behaviour (decisions, evidence classes, zoom/bank use), the pipeline's own gates as
guards (ink-checklist completeness; layer gate: diplomatic base letters in order inside the expansion), and the
independent signals on the final text (ink-verified G-word recall, Krüger precision on text columns).
"""
import argparse, collections, glob, json, os, re, sys, unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import common as C  # noqa: E402
import score as S  # noqa: E402
from agent import protocol as P  # noqa: E402


def lines_text(x, key='text'):
    if not x:
        return ''
    return '\n'.join((l.get(key, '') if isinstance(l, dict) else str(l)) for l in x)


def subseq(a, b):
    it = iter(b)
    return all(ch in it for ch in a)


def layer_gate(read):
    """Every diplomatic line's base letters appear, in order, inside its expansion (abbreviation omits, never
    substitutes). Returns (lines checked, lines failed)."""
    dip, exp = read.get('diplomatic') or [], read.get('expansion') or []
    n = f = 0
    for i, d in enumerate(dip):
        if i >= len(exp):
            break
        a = C.skel(d.get('text', '') if isinstance(d, dict) else str(d))
        b = C.skel(exp[i] if isinstance(exp[i], str) else (exp[i].get('text', '') if isinstance(exp[i], dict) else str(exp[i])))
        if a:
            n += 1
            f += not subseq(a, b)
    return n, f


_UNITS = {}


def unit_lines(key):
    """(record, number of checklist lines) of a unit, e.g. ('p_00058', 'g0r02_b03')."""
    if key not in _UNITS:
        leaf, unit = key
        rec = next(q for q in C.load({leaf}) if q['region'] == unit.split('_b')[0])
        from PIL import Image
        for u in P.units(rec, Image.open(rec['image']).convert('RGB'), P.checklist(rec)):
            _UNITS[(leaf, u['unit'])] = (rec, len(u['ck']['lines']))
    return _UNITS[key]


def load(run):
    out = {}
    for p in glob.glob(os.path.join(run, '*', '*.json')):
        t = json.load(open(p))
        out[(t['leaf'], t.get('unit', t['region']))] = t
    return out


def tools_of(t):
    if 'messages' in t:   # teacher trace: the read conversation and the adjudication conversation
        return [tc['function']['name'] for m in t['messages'] + (t.get('messages_adj') or [])
                for tc in m.get('tool_calls') or []]
    return [json.loads(x['tool']).get('name', '?') if x.get('tool', '').startswith('{') else '?'
            for x in t.get('log', []) if 'tool' in x]


def score(run, ref):
    R, X = load(ref), load(run)
    keys = sorted(set(R) & set(X))
    agg = collections.Counter()
    ev = collections.Counter()
    region_final = collections.defaultdict(list)
    for k in keys:
        r, x = R[k]['parsed'], X[k]['parsed']
        rr, xr = r.get('read', {}), x.get('read', {})
        ra, xa = r.get('adjudicate', {}), x.get('adjudicate', {})
        valid = not any('_parse_error' in v for v in x.values()) and 'read' in x and 'adjudicate' in x
        agg['units'] += 1
        agg['valid'] += valid
        for name, a_, b_ in [('blind', xr.get('blind'), rr.get('blind')),
                             ('constrained', xr.get('diplomatic'), rr.get('diplomatic')),
                             ('final', P.apply_decisions(xr.get('diplomatic'), xa.get('decisions'))[0],
                              P.apply_decisions(rr.get('diplomatic'), ra.get('decisions'))[0])]:
            sa, sb = C.skel_text(lines_text(a_)), C.skel_text(lines_text(b_))
            agg[f'{name}_edits'] += C.editdistance.eval(sa, sb)
            agg[f'{name}_chars'] += max(1, len(sb))
        for d in xa.get('decisions') or []:
            ev[str(d.get('evidence', '?')).split('|')[0]] += 1
        agg['decisions'] += len(xa.get('decisions') or [])
        agg['ref_decisions'] += len(ra.get('decisions') or [])
        tl = tools_of(X[k])
        agg['zoom'] += sum(t == 'zoom_line' for t in tl)
        agg['bank'] += sum(t.startswith('lookup') for t in tl)
        # gates
        rec, ck_lines = unit_lines(k)
        answered = len(((xr.get('ink_checklist') or {}).get('lines')) or [])
        agg['checklist_complete'] += answered >= ck_lines
        n, f = layer_gate(xr)
        agg['gate_lines'] += n
        agg['gate_fail'] += f
        final, unapplied = P.apply_decisions(xr.get('diplomatic'), xa.get('decisions'))
        agg['unapplied'] += len(unapplied)
        region_final[(k[0], rec['region'])].append((k[1], lines_text(final)))
    # independent signals per region (bands joined in order)
    g_hit = g_n = kr_hit = kr_n = 0
    for (leaf, reg), parts in region_final.items():
        text = '\n'.join(t for _, t in sorted(parts))
        gold = S.GOLD[(leaf, reg)]
        bag = collections.Counter(w for w in C.skel_text(text).split() if w)
        g_hit += sum((collections.Counter(gold) & bag).values())
        g_n += len(gold)
        if S.REF.get((leaf, reg), {}).get('role') == 'text-column':
            h, n = S.kruger_precision(text)
            kr_hit += h
            kr_n += n
    u = max(1, agg['units'])
    return {"run": run, "units": agg['units'], "valid": round(agg['valid'] / u, 3),
            "skel_blind": round(agg['blind_edits'] / agg['blind_chars'], 4) if agg['blind_chars'] else None,
            "skel_constrained": round(agg['constrained_edits'] / agg['constrained_chars'], 4) if agg['constrained_chars'] else None,
            "skel_final": round(agg['final_edits'] / agg['final_chars'], 4) if agg['final_chars'] else None,
            "decisions_per_unit": round(agg['decisions'] / u, 2), "unapplied_decisions": agg['unapplied'], "ref_decisions_per_unit": round(agg['ref_decisions'] / u, 2),
            "evidence": dict(ev), "zoom_per_unit": round(agg['zoom'] / u, 2), "bank_per_unit": round(agg['bank'] / u, 2),
            "checklist_complete": round(agg['checklist_complete'] / u, 3),
            "layer_gate_fail": round(agg['gate_fail'] / max(1, agg['gate_lines']), 3),
            "g_recall": round(g_hit / max(1, g_n), 4), "kruger_prec": round(kr_hit / max(1, kr_n), 4)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('runs', nargs='+')
    a = ap.parse_args()
    for r in a.runs:
        print(json.dumps(score(r, a.ref), ensure_ascii=False))
