"""An agent episode (teacher trace or student run) -> a ChurroIR fragment, so the JIT guards are IR validation.

    python dsl/from_agent.py traces_compact/p_00066/g0r01_b02.json     # prints the fragment and its violations

The unit's lines are the constrained diplomatic text with the adjudication decisions applied (protocol.apply_decisions);
each decision becomes an annotation on the span it produced: G / external -> `ann reading` (external with authority
and rival), unresolved -> `ann gap` with its glyph count. Bank-constrained readings from the read turn are kept the
same way. Decisions whose span cannot be located are reported as violations (V1), not dropped.
"""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import churroir as G  # noqa: E402
from agent import protocol as AP  # noqa: E402


def fragment(tr):
    read = tr['parsed'].get('read', {})
    adj = tr['parsed'].get('adjudicate', {})
    final, unapplied = AP.apply_decisions(read.get('diplomatic'), adj.get('decisions'))
    unit = tr.get('unit', tr['region'])
    doc = G.Doc(f"{tr['leaf']}_{unit}", 'manuscript', {"source": "agent episode", "model": tr.get('model', 'student')})
    P = G.Surface('S1', kind='page', attrs={"mode": "horizontal-tb", "dir": "ltr", "script": "latn"})
    Z = G.Zone('Z1', 'other', attrs={"region": tr['region'], "unit": unit})
    B = G.Block('B1')
    lid = {}
    for i, l in enumerate(final, 1):
        B.lines.append(G.Line(f'L{i}', l['text'] or ''))
        lid[str(l['line'])] = f'L{i}'
    Z.blocks.append(B)
    P.zones.append(Z)
    doc.pages.append(P)
    doc.units.append(G.Unit('U1', 'note', ['S1.Z1']))
    doc.marks['S1.Z1'] = {}
    for d in adj.get('decisions') or []:
        if d.get('id') in unapplied:
            doc.anns.append(G.Ann('reading', G.Span('S1.Z1.L?', d.get('text', '')), {"evidence": "unapplied"}))
            continue
        L = lid.get(str(d.get('line')))
        txt = (d.get('text') or '').strip()
        if not L or not txt:
            continue
        ev = str(d.get('evidence', '')).split('|')[0].strip()
        if ev == 'unresolved':
            m = re.search(r'\[\.\.\.(\d+)\.\.\.\]', txt)
            doc.anns.append(G.Ann('gap', G.Span(f'S1.Z1.{L}', txt),
                                  {"glyphs": str(d.get('glyph_count') or (m.group(1) if m else ''))}))
        else:
            a = {"evidence": ev}
            if ev == 'external':
                a.update({"authority": str(d.get('authority') or ''),
                          "rival": '|'.join(map(str, d.get('rejected_rivals') or []))})
            doc.anns.append(G.Ann('reading', G.Span(f'S1.Z1.{L}', txt), a))
    return doc


if __name__ == '__main__':
    tr = json.load(open(sys.argv[1]))
    doc = fragment(tr)
    print(G.dump(doc))
    for r, m in G.validate(G.parse(G.dump(doc))):
        print('VIOLATION', r, m)
