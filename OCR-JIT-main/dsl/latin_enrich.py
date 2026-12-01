"""Enrich a Latin ChurroIR fragment: expansion layer, typed abbreviations (linked to the notae iuris bank), resolved
legal citations (the repo's allegatio parser), bank-constrained readings.

    JIT_REPO=<ancient-text-ocr> python dsl/latin_enrich.py traces_compact/p_00061/g1r04_b09.json   # print one
    JIT_REPO=<ancient-text-ocr> python dsl/latin_enrich.py --stats traces_compact                    # corpus stats

Nothing here invents text: abbreviations come from aligning the agent's own diplomatic and expansion layers;
citations are resolved only by the repo's allegatio_parse.parse (closed authority files), and an unresolvable one is
kept with its reason.
"""
import collections, glob, json, os, re, sys, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import churroir as G  # noqa: E402
import from_agent as FA  # noqa: E402

REPO = os.environ.get('JIT_REPO', os.path.join(HERE, '..', '..', 'repo'))
sys.path.insert(0, os.path.join(REPO, 'tools'))
_cwd = os.getcwd()
os.chdir(REPO)
import allegatio_parse as AP  # noqa: E402
NOTAE = json.load(open('records/authority/notae_iuris.json'))['entries']
os.chdir(_cwd)

BANK = collections.defaultdict(list)
for e in NOTAE:
    BANK[unicodedata.normalize('NFC', e.get('characters') or '')].append(e)

SIGNS = {'⁊': 'tironian', 'ꝯ': 'sign', 'ꝫ': 'sign', 'ꝰ': 'sign', 'ꝭ': 'sign', 'ꝝ': 'sign', '÷': 'sign', 'ꝑ': 'sign',
         'ꝓ': 'sign', 'ꝗ': 'sign', 'ꝙ': 'sign'}
COMB_MACRON = {'̄', '̃', '̅', '̂', '̆'}
SUPERSCRIPT = {chr(c) for c in range(0x0363, 0x0370)}
WORK_SIGLA = {'ff', 'c', 'd', 'insti', 'inst', 'in', 'j', 'i', 's', 'e', 'eo', 'l', 'x', 'extra', 'au', 'nov'}


def skel(t):
    return G._base(t)


def subseq(a, b):
    it = iter(b)
    return all(c in it for c in a)


def align(dt, et):
    """Monotone alignment of diplomatic and expansion tokens (an abbreviation's base letters must occur, in order,
    in its expansion). Returns [(i, j)] index pairs."""
    n, m = len(dt), len(et)
    S = [[0.0] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        S[i][0], B[i][0] = S[i - 1][0] - 0.5, 'u'
    for j in range(1, m + 1):
        S[0][j], B[0][j] = S[0][j - 1] - 0.5, 'l'
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a, b = skel(dt[i - 1]), skel(et[j - 1])
            # an abbreviation keeps its first letter and omits, never substitutes
            match = (2.0 + (a == b)) if a and b and a[0] == b[0] and subseq(a, b) else -1.0
            S[i][j], B[i][j] = max((S[i - 1][j - 1] + match, 'd'), (S[i - 1][j] - 0.5, 'u'), (S[i][j - 1] - 0.5, 'l'))
    i, j, out = n, m, []
    while i > 0 and j > 0:
        mv = B[i][j]
        if mv == 'd':
            out.append((i - 1, j - 1)); i, j = i - 1, j - 1
        elif mv == 'u':
            i -= 1
        else:
            j -= 1
    return out[::-1]


def classify(d):
    nfd = unicodedata.normalize('NFD', d)
    marks = []
    if any(c in SUPERSCRIPT for c in nfd):
        marks.append('superscript letter')
    if any(c in COMB_MACRON for c in nfd):
        marks.append('macron/tilde')
    for ch, kind in SIGNS.items():
        if ch in d:
            marks.append(f'sign {ch}')
    if d.endswith(('.', '·', "'", '’')):
        marks.append('suspension point')
    bare = re.sub(r'[^\w]', '', unicodedata.normalize('NFC', d)).lower()
    hits = BANK.get(unicodedata.normalize('NFC', d)) or BANK.get(unicodedata.normalize('NFC', d.rstrip('.·')))
    if '⁊' in d and len(bare) <= 1:
        t = 'tironian'
    elif hits and any(h.get('juridical_grade') for h in hits) and bare in WORK_SIGLA | {'l', '§'}:
        t = 'nota-iuris'
    elif any(c in SUPERSCRIPT for c in nfd):
        t = 'superscript'
    elif any(ch in d for ch in SIGNS):
        t = 'sign'
    elif any(c in COMB_MACRON for c in nfd[:-1]) or "'" in d[:-1]:
        t = 'contraction'
    elif marks:
        t = 'suspension'
    else:
        t = 'other'
    return t, marks, hits


def strip_supplied(e):
    return re.sub(r'[\[\]()⟨⟩]', '', e)


def find_citations(text):
    """Runs of tokens that start at a citation siglum, parsed by the repo's allegatio parser."""
    toks = text.split()
    out, i = [], 0
    while i < len(toks):
        bare = re.sub(r'[^\w§]', '', unicodedata.normalize('NFD', toks[i])).lower()
        if bare in {'ff', 'c', 'insti', 'j', 's', 'in', 'x', 'extra'} or bare.startswith('§'):
            best = None
            for k in range(min(len(toks), i + 7), i + 1, -1):
                span = ' '.join(toks[i:k])
                os.chdir(REPO)
                try:
                    r = AP.parse(span)
                except Exception:  # noqa: BLE001
                    r = None
                finally:
                    os.chdir(_cwd)
                roles = {t['role'] for t in (r or {}).get('tokens', [])}
                if r and ('work' in roles or 'work-deictic' in roles) and ('lex' in roles or 'title' in roles or r.get('resolution')):
                    best = (k, span, r)
                    break
            if best:
                k, span, r = best
                out.append((span, r))
                i = k
                continue
        i += 1
    return out


def enrich(tr):
    doc = FA.fragment(tr)
    read = tr['parsed'].get('read', {})
    z = doc.pages[0].zones[0]
    lines = z.blocks[0].lines
    exp = read.get('expansion') or []
    stats = collections.Counter()
    for k, L in enumerate(lines):
        addr = f'S1.Z1.{L.id}'
        e = exp[k] if k < len(exp) else None
        e = e.get('text') if isinstance(e, dict) else e
        if e:
            doc.layers[(addr, 'expansion')] = (e, {})
            dt, et = L.text.split(), strip_supplied(e).split()
            seen = collections.Counter()
            for i, j in align(dt, et):
                d, x = dt[i], et[j]
                seen[d] += 1
                t, marks, hits = classify(d)
                real = [m for m in marks if m != 'suspension point']
                if skel(d) == skel(x) and not real:
                    continue                    # written out in full; a trailing point alone is punctuation
                if x.lower() in ('unexpanded', 'unexpanded]'):
                    continue
                a = {"expan": x, "type": t, "evidence": "G"}
                if marks:
                    a["mark"] = '; '.join(marks)
                if hits:
                    a["bank"] = 'notae:' + ','.join(str(h['id']) for h in hits[:3])
                doc.anns.append(G.Ann('abbr', G.Span(addr, d, seen[d]), a))
                stats[f'abbr:{t}'] += 1
                stats['abbr_bank_linked'] += bool(hits)
        for span, r in find_citations(L.text):
            res = r.get('resolution') or {}
            a = {"resolved": 'yes' if res.get('citation') else 'no', "work": r.get('corpus') or 'unknown',
                 "parse": r.get('literal_parse', '')[:120]}
            if res.get('citation'):
                a.update({"ref": res['citation'], "rubric": res.get('title_rubric_matched') or '',
                          "incipit": res.get('incipit_of_that_lex') or ''})
            else:
                a["reason"] = '; '.join(map(str, r.get('unresolved_because') or [])) or 'no title or lex resolvable'
            doc.anns.append(G.Ann('cite', G.Span(addr, span), a))
            stats['cite'] += 1
            stats['cite_resolved'] += bool(res.get('citation'))
    for c in read.get('constrained_by_authority') or []:
        stats['constrained'] += 1
    return doc, stats


if __name__ == '__main__':
    if sys.argv[1] == '--stats':
        tot, viol, n = collections.Counter(), collections.Counter(), 0
        for f in glob.glob(os.path.join(sys.argv[2], '*', '*.json')):
            tr = json.load(open(f))
            if any('_parse_error' in v for v in tr['parsed'].values()):
                continue
            doc, st = enrich(tr)
            n += 1
            tot.update(st)
            for r, _ in G.validate(G.parse(G.dump(doc))):
                viol[r] += 1
        print('episodes', n); print(dict(sorted(tot.items()))); print('violations', dict(viol))
    else:
        doc, st = enrich(json.load(open(sys.argv[1])))
        print(G.dump(doc)); print(dict(st))
        for r, m in G.validate(G.parse(G.dump(doc))):
            print('VIOLATION', r, m)
