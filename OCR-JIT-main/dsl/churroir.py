"""ChurroIR: a surface-graph intermediate representation for layout-aware historical transcription (see SPEC.md).
Model, text parser/printer, validator.

    python dsl/churroir.py check file.cir [...]    # parse + validate, print violations

Reads the earlier PGIR syntax too (`pgir 0.1` header, `page` statements).
"""
import json, re, shlex, sys, unicodedata
from dataclasses import dataclass, field

MODES = {'horizontal-tb', 'vertical-rl', 'vertical-lr'}
DIRS = {'ltr', 'rtl'}
PROFILES = {
    'manuscript': {
        'zone': {'text-column', 'gloss-column', 'marginal-note', 'key-letter', 'display', 'running-head',
                 'foliation', 'interlinear', 'residual', 'table', 'other'},
        'role': {'body', 'gloss', 'lemma', 'note', 'signature', 'rubric', 'row', 'header'},
        'unit': {'gloss', 'note', 'law', 'other'},
        'rel': {'order', 'continues', 'part_of', 'caption_of', 'glosses', 'cues', 'inserted_at', 'corrects', 'cites',
                'straddles', 'parallel', 'variant', 'precedes'},
        'ann': {'gap', 'unclear', 'glyph', 'lang', 'abbr', 'correction', 'rubricated', 'reading', 'addition',
                'cite', 'lemma', 'paragraph-mark', 'manicule', 'initial', 'rubric', 'signe'},
    },
    'newspaper': {
        'zone': {'article', 'advert', 'image', 'margin', 'head', 'table', 'other'},
        'role': {'body', 'title', 'subtitle', 'byline', 'caption', 'price', 'row', 'header'},
        'unit': {'article', 'advert', 'image', 'notice', 'margin', 'head', 'table', 'other'},
        'rel': {'order', 'continues', 'part_of', 'caption_of', 'title_of', 'byline_of', 'jump', 'parallel', 'variant',
                'precedes'},
        'ann': {'gap', 'unclear', 'glyph', 'lang', 'emph', 'addition'},
    },
}
TEXT_ZONES_EXCLUDED = {'image'}          # zones that may legitimately hold no text
ABBR_TYPES = {'suspension', 'contraction', 'superscript', 'sign', 'tironian', 'nota-iuris', 'other'}
CORRECTION_KINDS = {'deletion', 'insertion', 'substitution', 'expunction', 'erasure', 'transposition'}
LAYERS = {'expansion', 'normalized', 'translation'}
SURFACE_KINDS = {'page', 'fold-middle', 'scroll', 'roll', 'leaf', 'opening', 'inscription', 'other'}


@dataclass
class Line:
    id: str
    text: str
    attrs: dict = field(default_factory=dict)       # hand=, col=/span= for table cells, ...


@dataclass
class Block:
    id: str
    role: str = 'body'
    lines: list = field(default_factory=list)
    attrs: dict = field(default_factory=dict)


@dataclass
class Zone:
    id: str
    kind: str
    blocks: list = field(default_factory=list)
    attrs: dict = field(default_factory=dict)


@dataclass
class Surface:
    """A written surface: a page, the central strip of a newspaper fold, a scroll, an inscription..."""
    id: str
    zones: list = field(default_factory=list)
    attrs: dict = field(default_factory=dict)
    kind: str = 'page'


Page = Surface   # the PGIR name


@dataclass
class Unit:
    id: str
    kind: str
    members: list = field(default_factory=list)     # addresses of zones/blocks
    attrs: dict = field(default_factory=dict)


@dataclass
class Span:
    addr: str            # line address
    quote: str = None    # substring of the line; None = the whole node
    occ: int = 1


@dataclass
class Rel:
    type: str
    src: Span
    dst: Span
    attrs: dict = field(default_factory=dict)


@dataclass
class Ann:
    type: str
    span: Span
    attrs: dict = field(default_factory=dict)


@dataclass
class Doc:
    id: str
    profile: str
    attrs: dict = field(default_factory=dict)
    pages: list = field(default_factory=list)       # surfaces, in document order
    units: list = field(default_factory=list)
    orders: dict = field(default_factory=dict)      # page id -> [zone ids]
    rels: list = field(default_factory=list)
    anns: list = field(default_factory=list)
    marks: dict = field(default_factory=dict)       # address -> {'orphan': reason, 'untied': reason}
    declared: dict = field(default_factory=dict)    # extension vocabulary: ('rel'|'ann'|'zone'|..., name) -> definition
    hands: dict = field(default_factory=dict)       # hand id -> attrs (desc=, layer=, date=...)
    layers: dict = field(default_factory=dict)      # (line address, layer) -> (text, attrs): expansion, normalized, translation
    witnesses: dict = field(default_factory=dict)   # witness id -> attrs (ref=, siglum=...)

    # ---- addressing ----
    def index(self):
        ix = {}
        for p in self.pages:
            ix[p.id] = p
            for z in p.zones:
                ix[f'{p.id}.{z.id}'] = z
                for b in z.blocks:
                    ix[f'{p.id}.{z.id}.{b.id}'] = b
                    for l in b.lines:
                        ix[f'{p.id}.{z.id}.{b.id}.{l.id}'] = l
                        if b.id == 'B1':
                            ix.setdefault(f'{p.id}.{z.id}.{l.id}', l)
        for u in self.units:
            ix[u.id] = u
        return ix


# ------------------------------------------------------------------ parsing
def _kv(tokens):
    out, rest = {}, []
    for t in tokens:
        if '=' in t and not t.startswith('"'):
            k, v = t.split('=', 1)
            out[k] = v
        else:
            rest.append(t)
    return out, rest


def _span(tokens):
    """['P1.Z1.L7', '"imperatoris"#2'] -> Span, tokens consumed"""
    addr, quote, occ, used = tokens[0], None, 1, 1
    if len(tokens) > 1 and tokens[1].startswith('\x00Q'):
        q = tokens[1][2:]
        m = re.match(r'(.*)\x00#(\d+)$', q, re.S)
        quote, occ = (m.group(1), int(m.group(2))) if m else (q, 1)
        used = 2
    return Span(addr, quote, occ), used


def _tokenize(line):
    """shlex-like split where JSON strings become single tokens tagged \\x00Q (with '#n' occurrence suffix)."""
    toks, i, s = [], 0, line
    while i < len(s):
        if s[i].isspace():
            i += 1
            continue
        if s[i] == '#' and (i == 0 or s[i - 1].isspace()):
            break                                            # comment
        if s[i] == '"':
            val, j = json.JSONDecoder().raw_decode(s, i)
            occ = ''
            m = re.match(r'#(\d+)', s[j:])
            if m:
                occ, j = '\x00#' + m.group(1), j + m.end()
            toks.append('\x00Q' + val + occ)
            i = j
            continue
        m = re.match(r'(\w[\w.:-]*)=("(?:[^"\\]|\\.)*")', s[i:])
        if m:                                                # key="value with spaces"
            toks.append(m.group(1) + '=' + json.loads(m.group(2)))
            i += m.end()
            continue
        j = i
        while j < len(s) and not s[j].isspace():
            j += 1
        toks.append(s[i:j])
        i = j
    return toks


def parse(text):
    doc, page, zone, block = None, None, None, None
    for n, raw in enumerate(text.splitlines(), 1):
        toks = _tokenize(raw)
        if not toks:
            continue
        head, args = toks[0], toks[1:]
        try:
            if head in ('pgir', 'churroir'):
                continue
            if head == 'doc':
                kv, rest = _kv(args[1:])
                doc = Doc(args[0], kv.pop('profile', 'manuscript'), kv)
            elif head in ('surface', 'page'):
                kv, _ = _kv(args[1:])
                page = Surface(args[0], attrs=kv, kind=kv.pop('kind', 'page'))
                doc.pages.append(page)
                zone = block = None
            elif head == 'zone':
                kv, _ = _kv(args[1:])
                zone = Zone(args[0], kv.pop('kind', 'other'), attrs=kv)
                page.zones.append(zone)
                block = None
            elif head == 'block':
                kv, _ = _kv(args[1:])
                block = Block(args[0], kv.pop('role', 'body'), attrs=kv)
                zone.blocks.append(block)
            elif head == 'line':
                if block is None:                            # implicit single block
                    block = Block('B1')
                    zone.blocks.append(block)
                text_tok = next((t for t in args[1:] if t.startswith('\x00Q')), '\x00Q')
                kv, _ = _kv([t for t in args[1:] if not t.startswith('\x00Q')])
                block.lines.append(Line(args[0], text_tok[2:].split('\x00#')[0], kv))
            elif head == 'unit':
                kv, _ = _kv(args[1:])
                members = [m for m in kv.pop('zones', '').split(',') if m]
                doc.units.append(Unit(args[0], kv.pop('kind', 'other'), members, kv))
            elif head == 'order':
                pid = args[0].rstrip(':')
                doc.orders[pid] = [a for a in args[1:] if a not in ('<', '->')]
            elif head == 'rel':
                rtype = args[0]
                s, used = _span(args[1:])
                k = 1 + used
                assert args[k] == '->', f'expected -> in rel at line {n}'
                d, used2 = _span(args[k + 1:])
                kv, _ = _kv(args[k + 1 + used2:])
                doc.rels.append(Rel(rtype, s, d, kv))
            elif head == 'ann':
                atype = args[0]
                s, used = _span(args[1:])
                kv, _ = _kv(args[1 + used:])
                doc.anns.append(Ann(atype, s, kv))
            elif head == 'text':           # an aligned layer of a line: `text S1.Z1.L7 layer=expansion "..."`
                kv, _ = _kv([t for t in args[1:] if not t.startswith('\x00Q')])
                val = next((t[2:].split('\x00#')[0] for t in args[1:] if t.startswith('\x00Q')), '')
                layer = kv.pop('layer', 'expansion')
                doc.layers[(args[0], layer)] = (val, kv)
            elif head in ('hand', 'witness'):
                kv, _ = _kv(args[1:])
                (doc.hands if head == 'hand' else doc.witnesses)[args[0]] = kv
            elif head == 'declare':      # open vocabulary: `declare rel citation_anchors_to_line "definition"`
                defn = next((t[2:] for t in args[2:] if t.startswith('\x00Q')), '')
                doc.declared[(args[0], args[1])] = defn
            elif head in ('orphan', 'untied'):
                kv, _ = _kv(args[1:])
                doc.marks.setdefault(args[0], {})[head] = kv.get('reason', '')
            else:
                raise ValueError(f'unknown statement {head!r}')
        except Exception as e:  # noqa: BLE001 - report the line
            raise ValueError(f'line {n}: {e}: {raw.strip()[:120]}') from e
    return doc


# ------------------------------------------------------------------ printing
def _q(s):
    return json.dumps(s, ensure_ascii=False)


def _attrs(d):
    return ''.join(f' {k}={_q(v) if (" " in str(v) or not str(v)) else v}' for k, v in d.items())


def _sp(s):
    return s.addr + (f' {_q(s.quote)}' + (f'#{s.occ}' if s.occ != 1 else '') if s.quote is not None else '')


def dump(doc):
    out = ['churroir 0.2', f'doc {doc.id} profile={doc.profile}{_attrs(doc.attrs)}']
    out += [f'declare {k} {n} {_q(v)}' for (k, n), v in doc.declared.items()]
    out += [f'hand {h}{_attrs(a)}' for h, a in doc.hands.items()]
    out += [f'witness {w}{_attrs(a)}' for w, a in doc.witnesses.items()] + ['']
    for p in doc.pages:
        out.append(f'surface {p.id} kind={p.kind}{_attrs(p.attrs)}')
        for z in p.zones:
            out.append(f'zone {z.id} kind={z.kind}{_attrs(z.attrs)}')
            implicit = len(z.blocks) == 1 and z.blocks[0].id == 'B1' and z.blocks[0].role == 'body' and not z.blocks[0].attrs
            for b in z.blocks:
                if not implicit:
                    out.append(f'  block {b.id} role={b.role}{_attrs(b.attrs)}')
                for l in b.lines:
                    out.append(f'{"    " if not implicit else "  "}line {l.id}{_attrs(l.attrs)} {_q(l.text)}')
        if p.id in doc.orders:
            out.append(f'order {p.id}: ' + ' '.join(doc.orders[p.id]))
        out.append('')
    for u in doc.units:
        out.append(f'unit {u.id} kind={u.kind} zones={",".join(u.members)}{_attrs(u.attrs)}')
    for a, m in doc.marks.items():
        for k, v in m.items():
            out.append(f'{k} {a} reason={_q(v)}')
    for r in doc.rels:
        out.append(f'rel {r.type} {_sp(r.src)} -> {_sp(r.dst)}{_attrs(r.attrs)}')
    for (addr, layer), (val, kv) in doc.layers.items():
        out.append(f'text {addr} layer={layer}{_attrs(kv)} {_q(val)}')
    for a in doc.anns:
        out.append(f'ann {a.type} {_sp(a.span)}{_attrs(a.attrs)}')
    return '\n'.join(out) + '\n'


# ------------------------------------------------------------------ validation (the JIT guards)
def _base(s):
    """Base letters only, as the repo's seat_score.skel: marks and signs dropped, u/v and i/j folded."""
    s = unicodedata.normalize('NFD', s or '')
    s = ''.join(c for c in s if not unicodedata.combining(c)).lower().translate(str.maketrans('ꝑꝓꝗꝛſıꝺ', 'ppqrsid'))
    return re.sub(r'[^a-z]', '', s.replace('v', 'u').replace('j', 'i'))


def _layer_ok(lower, upper):
    """The layer gate. Every base letter of `lower` must be matched, in order, by a letter of `upper` or absorbed by a
    gap `[...n...]` declared in `upper`; `upper` may add letters freely (an expansion supplies what was omitted).
    A substituted letter fails: abbreviation omits, it never substitutes."""
    WILD = '\x00'
    pat = ''.join(WILD if i % 2 else _base(p)
                  for i, p in enumerate(re.split(r'(\[\s*(?:\.\.\.[^\]]*|…)\])', upper)))
    low = _base(lower)
    n, m = len(low), len(pat)
    ok = [[False] * (m + 1) for _ in range(n + 1)]   # ok[i][j]: low[i:] can be placed in pat[j:]
    for j in range(m + 1):
        ok[n][j] = True
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if pat[j] == WILD:
                ok[i][j] = ok[i + 1][j] or ok[i][j + 1]          # the gap absorbs low[i], or ends here
            else:
                ok[i][j] = (pat[j] == low[i] and ok[i + 1][j + 1]) or ok[i][j + 1]
    return ok[0][0]


def validate(doc):
    """-> list of (rule, message). Empty list = the reading is admissible."""
    V, ix = [], doc.index()
    prof = PROFILES.get(doc.profile)
    if prof is None:
        return [('V0', f'unknown profile {doc.profile}')]
    # a profile's vocabulary is a default, not a closure: a document may declare more (with a definition)
    prof = {k: set(v) | {n for (kk, n) in doc.declared if kk == k} for k, v in prof.items()}

    def resolve(span, what):
        if ':' in span.addr:                         # an address in another witness: W2:S1.Z3.L4
            w = span.addr.split(':', 1)[0]
            if w not in doc.witnesses:
                V.append(('V13', f'{what}: address {span.addr} uses undeclared witness {w}'))
            return None
        node = ix.get(span.addr)
        if node is None:
            V.append(('V1', f'{what}: unresolved address {span.addr}'))
            return None
        if span.quote is not None:
            if not isinstance(node, Line):
                V.append(('V1', f'{what}: a quoted span needs a line address, got {span.addr}'))
            elif node.text.count(span.quote) < span.occ:
                V.append(('V1', f'{what}: {span.quote!r} (occurrence {span.occ}) not in {span.addr}'))
        return node

    # V1 ids unique
    for p in doc.pages:
        if [z.id for z in p.zones].count(None):
            pass
        ids = [z.id for z in p.zones]
        for d in {i for i in ids if ids.count(i) > 1}:
            V.append(('V1', f'duplicate zone id {p.id}.{d}'))
    uids = [u.id for u in doc.units]
    for d in {i for i in uids if uids.count(i) > 1}:
        V.append(('V1', f'duplicate unit id {d}'))
    # V2 modes; vocabulary
    for p in doc.pages:
        for obj, where in [(p, p.id)] + [(z, f'{p.id}.{z.id}') for z in p.zones]:
            if obj.attrs.get('mode', 'horizontal-tb') not in MODES:
                V.append(('V2', f'{where}: bad mode {obj.attrs.get("mode")}'))
            if obj.attrs.get('dir', 'ltr') not in DIRS:
                V.append(('V2', f'{where}: bad dir {obj.attrs.get("dir")}'))
        for z in p.zones:
            if z.kind not in prof['zone']:
                V.append(('V2', f'{p.id}.{z.id}: zone kind {z.kind!r} not in the {doc.profile} profile'))
            for b in z.blocks:
                if b.role not in prof['role']:
                    V.append(('V2', f'{p.id}.{z.id}.{b.id}: role {b.role!r} not in the {doc.profile} profile'))
    for u in doc.units:
        if u.kind not in prof['unit']:
            V.append(('V2', f'{u.id}: unit kind {u.kind!r} not in the {doc.profile} profile'))
        for m in u.members:
            if m not in ix:
                V.append(('V1', f'{u.id}: member {m} does not resolve'))
    for p in doc.pages:
        if p.kind not in SURFACE_KINDS:
            V.append(('V2', f'{p.id}: surface kind {p.kind!r} not in {sorted(SURFACE_KINDS)}'))
    # V8b layer gate per line: diplomatic base letters in order inside the expansion, and the expansion's inside the
    # normalized text (the pipeline's cross-layer gate; an abbreviation omits letters, never substitutes them)
    for (addr, layer), (val, _) in doc.layers.items():
        if layer not in LAYERS:
            V.append(('V2', f'text {addr}: unknown layer {layer!r}'))
            continue
        node = ix.get(addr)
        if not isinstance(node, Line):
            V.append(('V1', f'text {addr}: not a line address'))
            continue
        lower = {'expansion': node.text, 'normalized': doc.layers.get((addr, 'expansion'), (None,))[0]}.get(layer)
        if lower and layer != 'translation' and doc.profile == 'manuscript':
            if not _layer_ok(lower, val):
                V.append(('V8', f'layer gate: {layer} of {addr} does not contain the letters of the layer below'))
    # V15 citations: a citation says what it cites, or says why it cannot
    for a in doc.anns:
        if a.type == 'cite':
            res = a.attrs.get('resolved', 'yes')
            if res == 'yes' and not a.attrs.get('ref'):
                V.append(('V15', f'citation {a.span.quote!r} at {a.span.addr} is marked resolved but has no ref'))
            if res in ('no', 'ambiguous') and not a.attrs.get('reason'):
                V.append(('V15', f'unresolved citation {a.span.quote!r} at {a.span.addr} gives no reason'))
        if a.type == 'abbr' and a.attrs.get('type') and a.attrs['type'] not in ABBR_TYPES:
            V.append(('V7', f'abbr {a.span.quote!r}: type {a.attrs["type"]!r} not in {sorted(ABBR_TYPES)}'))
        if a.type == 'correction' and a.attrs.get('kind') and a.attrs['kind'] not in CORRECTION_KINDS:
            V.append(('V7', f'correction at {a.span.addr}: kind {a.attrs["kind"]!r} not in {sorted(CORRECTION_KINDS)}'))
    # V12 hands: every hand= names a declared hand; an addition says whose hand added it
    used = []
    for p in doc.pages:
        for z in p.zones:
            used += [(z.attrs.get('hand'), f'{p.id}.{z.id}')]
            for b in z.blocks:
                used += [(b.attrs.get('hand'), f'{p.id}.{z.id}.{b.id}')]
                used += [(l.attrs.get('hand'), f'{p.id}.{z.id}.{b.id}.{l.id}') for l in b.lines]
    used += [(a.attrs.get('hand'), f'ann {a.type} at {a.span.addr}') for a in doc.anns]
    for h, where in used:
        if h and h not in doc.hands:
            V.append(('V12', f'{where}: hand {h} is not declared'))
    for a in doc.anns:
        if a.type == 'addition' and not a.attrs.get('hand'):
            V.append(('V12', f'addition at {a.span.addr} does not say whose hand added it'))
    # V14 tables: rows/header blocks, consistent column counts (cells may span columns)
    for p in doc.pages:
        for z in p.zones:
            if z.kind != 'table':
                continue
            widths = set()
            for b in z.blocks:
                if b.role not in ('row', 'header', 'caption', 'title'):
                    V.append(('V14', f'{p.id}.{z.id}.{b.id}: a table block must be a row or header, got {b.role!r}'))
                if b.role in ('row', 'header'):
                    try:
                        widths.add(sum(int(l.attrs.get('span', 1)) for l in b.lines))
                    except ValueError:
                        V.append(('V14', f'{p.id}.{z.id}.{b.id}: non-integer span'))
            if len(widths) > 1:
                V.append(('V14', f'{p.id}.{z.id}: rows have different widths {sorted(widths)}'))
    # V3 reading order: total over text-bearing zones
    for p in doc.pages:
        textz = [z.id for z in p.zones if any(l.text.strip() for b in z.blocks for l in b.lines)]
        order = doc.orders.get(p.id)
        if order is None:
            if len(textz) > 1:
                V.append(('V3', f'{p.id}: no reading order declared for {len(textz)} text zones'))
            continue
        for z in set(textz) - set(order):
            V.append(('V3', f'{p.id}: text zone {z} missing from the reading order'))
        for z in {o for o in order if order.count(o) > 1}:
            V.append(('V3', f'{p.id}: zone {z} appears twice in the reading order'))
        for z in set(order) - {z.id for z in p.zones}:
            V.append(('V3', f'{p.id}: reading order names unknown zone {z}'))
    # V4 continuation chains
    nxt = {}
    for r in doc.rels:
        if r.type not in prof['rel']:
            V.append(('V2', f'relation {r.type!r} not in the {doc.profile} profile'))
        resolve(r.src, f'rel {r.type} src')
        resolve(r.dst, f'rel {r.type} dst')
        if r.type in ('continues', 'jump'):
            nxt.setdefault(r.src.addr, []).append(r.dst.addr)
    for start in nxt:
        seen, cur = set(), start
        while cur in nxt:
            if cur in seen:
                V.append(('V4', f'continuation cycle through {cur}'))
                break
            seen.add(cur)
            cur = nxt[cur][0]
    zone_unit = {}
    for u in doc.units:
        for m in u.members:
            zone_unit.setdefault('.'.join(m.split('.')[:2]), set()).add(u.id)
    for r in doc.rels:
        if r.type in ('continues', 'jump'):
            a, b = ('.'.join(x.addr.split('.')[:2]) for x in (r.src, r.dst))
            if zone_unit.get(a) and zone_unit.get(b) and not zone_unit[a] & zone_unit[b]:
                V.append(('V4', f'{r.type} {a} -> {b} joins zones of different units'))
    # V5 every text zone in a unit, or orphan
    for p in doc.pages:
        for z in p.zones:
            addr = f'{p.id}.{z.id}'
            has_text = any(l.text.strip() for b in z.blocks for l in b.lines)
            in_unit = addr in zone_unit or any(k.startswith(addr + '.') for k in zone_unit)
            if has_text and not in_unit and 'orphan' not in doc.marks.get(addr, {}) and z.kind not in TEXT_ZONES_EXCLUDED:
                V.append(('V5', f'{addr}: text zone belongs to no unit and is not declared orphan'))
    # annotations
    for a in doc.anns:
        if a.type not in prof['ann']:
            V.append(('V2', f'annotation {a.type!r} not in the {doc.profile} profile'))
        resolve(a.span, f'ann {a.type}')
        if a.type == 'gap' and not str(a.attrs.get('glyphs', '')).isdigit():
            V.append(('V6', f'gap at {a.span.addr} has no glyph count'))
        if a.type == 'reading':      # an adjudicated span: evidence class, and for external the authority + rival
            ev = a.attrs.get('evidence')
            if ev not in ('G', 'external'):
                V.append(('V7', f'reading {a.span.quote!r} at {a.span.addr}: evidence must be G or external, got {ev!r}'))
            elif ev == 'external' and not (a.attrs.get('authority') and a.attrs.get('rival')):
                V.append(('V7', f'external reading {a.span.quote!r} at {a.span.addr} lacks authority/rival'))
        if a.type == 'abbr':
            if not a.attrs.get('expan') or not a.attrs.get('evidence'):
                V.append(('V7', f'abbr {a.span.quote!r} at {a.span.addr} lacks expan/evidence'))
            elif a.attrs['evidence'] == 'external' and not (a.attrs.get('authority') and a.attrs.get('rival')):
                V.append(('V7', f'external abbr {a.span.quote!r} at {a.span.addr} lacks authority/rival'))
            base, exp = _base(a.span.quote or ''), _base(a.attrs.get('expan', ''))
            it = iter(exp)
            if base and not all(c in it for c in base):
                V.append(('V8', f'layer gate: {a.span.quote!r} -> {a.attrs.get("expan")!r} at {a.span.addr}'))
    # V6 a transcriber's gap mark without a count: `[...]` / `[…]` (printed dot leaders are text, not gaps)
    for addr, node in ix.items():
        if isinstance(node, Line) and re.search(r'\[\s*(\.\.\.|…)\s*\]', node.text) and addr.count('.') >= 3:
            V.append(('V6', f'{addr}: an ellipsis without a glyph count'))
    # V9 / V10 manuscript
    if doc.profile == 'manuscript':
        tied = {r.src.addr for r in doc.rels if r.type == 'glosses'}
        for u in doc.units:
            if u.kind == 'gloss' and not any(m in tied or any(t.startswith(m) for t in tied) for m in u.members) \
                    and 'untied' not in doc.marks.get(u.id, {}):
                V.append(('V9', f'gloss {u.id} is tied to no lemma and not declared untied'))
        series = {}
        for r in doc.rels:
            if r.type == 'cues':
                src = ix.get(r.src.addr)
                zaddr = '.'.join(r.src.addr.split('.')[:2])
                z = ix.get(zaddr)
                if not isinstance(z, Zone) or z.kind != 'key-letter':
                    V.append(('V10', f'cue source {r.src.addr} is not in a key-letter zone'))
                if isinstance(src, Line):
                    series.setdefault(zaddr, []).append(src.text.strip())
        for zaddr, letters in series.items():
            for l in {x for x in letters if letters.count(x) > 1}:
                V.append(('V10', f'key letter {l!r} repeated in series {zaddr}'))
    # V11 newspaper
    if doc.profile == 'newspaper':
        for p in doc.pages:
            for z in p.zones:
                if z.kind == 'article':
                    roles = [b.role for b in z.blocks]
                    if roles.count('title') > 1:
                        V.append(('V11', f'{p.id}.{z.id}: more than one title'))
        for u in doc.units:
            if u.kind == 'article':
                roles = [b.role for m in u.members for b in (ix[m].blocks if isinstance(ix.get(m), Zone) else
                                                               [ix[m]] if isinstance(ix.get(m), Block) else [])]
                if 'body' not in roles:
                    V.append(('V11', f'article {u.id} has no body block'))
    return V


def text_of(doc, sep='\n'):
    """Plain text in declared reading order (zones in `order`, then blocks and lines in sequence)."""
    out = []
    for p in doc.pages:
        zones = {z.id: z for z in p.zones}
        for zid in doc.orders.get(p.id, [z.id for z in p.zones]):
            z = zones.get(zid)
            if z:
                out += [l.text for b in z.blocks for l in b.lines]
    return sep.join(out)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        for f in sys.argv[2:]:
            d = parse(open(f, encoding='utf-8').read())
            v = validate(d)
            print(f, 'OK' if not v else f'{len(v)} violation(s)')
            for rule, msg in v[:20]:
                print(f'  {rule} {msg}')
