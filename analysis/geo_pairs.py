"""Track A: one pairwise question for every join, with richer inputs (semantics = more context, geometry = layout cues).

    "A ends a stretch of text, B starts one. Is B read right after A?"  -> yes / no (we use P(yes))

Boundary joins (line i -> line i+1 of the same box) and successor joins (end of run k -> start of a nearby run q) are
the same question, so one model learns both. Successor candidates are ALL runs in the 8 nearest boxes (edge distance)
plus the own box: no cap, so the right answer is almost always among them (the kit's 24-run cap kept it in only 36%).

Variants differ ONLY in what the prompt shows:
    P0  last column of A, first column of B (text only)
    P1  + semantics: up to 2 columns on each side
    P2  + geometry: P0 plus box position, column index, char count vs a full column, where B's box lies
    P3  both
Labels from Claude's page groupings (claude_groups_dev). Cross-validation: dev folds grouped by newspaper issue
(jb_XXXX), 2 halves balanced by line count.

    cd OCR-JIT-main && .venv/bin/python ../analysis/geo_pairs.py "$PWD" runs/geo_pairs
writes split.json and train_<V>_cv<k>.jsonl (training rows of the folds OUTSIDE half k); optional 3rd arg = variants.
    round 2: NEG_NEAR=15 NEG_RAND=2 NEG_END=8 .venv/bin/python ../analysis/geo_pairs.py "$PWD" runs/geo_pairs_hn P1,P3
Other scripts import this module for the prompts and the page/run/candidate logic.
"""
import json, os, random, re, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.environ.get('KIT') or os.path.join(HERE, '..', 'OCR-JIT-main')
sys.path.insert(0, os.path.join(KIT, 'ecpo'))
import successor as S          # noqa: E402

SYSTEM = "You reconstruct articles from OCR lines of a 1920s-30s Chinese newspaper (vertical columns, right to left)."
VARIANTS = ('P0', 'P1', 'P2', 'P3')
K_BOXES = 8
# negatives per successor question (round 1: 3/1/2; round 2 'hard negatives': NEG_NEAR=15 NEG_RAND=2 NEG_END=8)
NEG_NEAR, NEG_RAND, NEG_END = (int(os.environ.get(k, d)) for k, d in (('NEG_NEAR', 3), ('NEG_RAND', 1), ('NEG_END', 2)))
MAX_CANDS = 64    # recall of the gold successor on Claude's dev runs: 0.971 at 64, 0.994 uncapped (median 65)


# ---------- page geometry ----------
def box_xywh(b):
    return tuple(map(float, b.split(',')))


def edge_dist(a, b):
    x, y, w, h = a; ox, oy, ow, oh = b
    return max(0, x - (ox + ow), ox - (x + w)) + max(0, oy - (y + h), y - (oy + oh))


class Page:
    def __init__(self, L, B):
        self.L, self.B = L, B
        self.bx = S.boxes_of(B)                                   # [(box, [line ids])] in OCR order
        self.where = {i: (k, pos) for k, (_, ids) in enumerate(self.bx) for pos, i in enumerate(ids)}
        xs = [box_xywh(b) for b, _ in self.bx]
        self.X0 = min(x for x, _, _, _ in xs); self.X1 = max(x + w for x, _, w, _ in xs)
        self.Y0 = min(y for _, y, _, _ in xs); self.Y1 = max(y + h for _, y, _, h in xs)
        self.cap = {}
        for k, (_, ids) in enumerate(self.bx):                    # chars in a full column ~ 90th percentile length
            ls = sorted(len(L[i]) for i in ids)
            self.cap[k] = max(1, ls[int(0.9 * (len(ls) - 1))])

    def region(self, k):
        x, y, w, h = box_xywh(self.bx[k][0])
        cx = (x + w / 2 - self.X0) / max(1, self.X1 - self.X0); cy = (y + h / 2 - self.Y0) / max(1, self.Y1 - self.Y0)
        v = 'upper' if cy < 1 / 3 else 'lower' if cy > 2 / 3 else 'middle'
        hz = 'right' if cx > 2 / 3 else 'left' if cx < 1 / 3 else 'centre'
        return f'{v}-{hz}'

    def box_desc(self, k):
        return f'{self.region(k)} of the page, {len(self.bx[k][1])} columns, a full column holds ~{self.cap[k]} chars'

    def col_desc(self, i):
        k, pos = self.where[i]; n = len(self.L[i]); cap = self.cap[k]
        fill = 'full' if n >= 0.85 * cap else 'short' if n <= 0.5 * cap else 'partly filled'
        return f'column {pos + 1}/{len(self.bx[k][1])} of its box, {n} chars, {fill}'

    def relation(self, ka, kb):
        """Where box kb lies as seen from box ka (vertical right-to-left layout)."""
        x, y, w, h = box_xywh(self.bx[ka][0]); ox, oy, ow, oh = box_xywh(self.bx[kb][0])
        W = max(1, self.X1 - self.X0)
        xo = max(0, min(x + w, ox + ow) - max(x, ox)) / max(1, min(w, ow))
        yo = max(0, min(y + h, oy + oh) - max(y, oy)) / max(1, min(h, oh))
        if yo >= 0.3 and xo < 0.3:
            d = 'to the left' if ox + ow <= x + w / 2 else 'to the right'
        elif xo >= 0.3:
            d = 'below' if oy >= y + h / 2 else 'above'
        else:
            d = ('lower' if oy > y else 'upper') + '-' + ('left' if ox < x else 'right')
        top = ', top-aligned' if abs(oy - y) < 0.02 * (self.Y1 - self.Y0) else ''
        return f'in another box {d}, gap {round(100 * edge_dist((x, y, w, h), (ox, oy, ow, oh)) / W)}% of page width{top}'

    def col_xy(self, i):
        """Estimated centre-x and top of line i's column (columns run right to left inside a box)."""
        k, pos = self.where[i]; x, y, w, h = box_xywh(self.bx[k][0]); n = len(self.bx[k][1])
        return x + w * (1 - (pos + 0.5) / n), y


# ---------- runs and candidates ----------
def runs_from(P, cont):
    """cont(i) -> True if line i+1 continues line i (only asked inside a box). Returns runs (lists of line ids)."""
    R, cur = [], [0]
    for i in range(1, len(P.L)):
        if P.B[i] == P.B[i - 1] and cont(i - 1):
            cur.append(i)
        else:
            R.append(cur); cur = [i]
    R.append(cur)
    return R


def candidates(P, R, k):
    """Runs (except k) in run k's box and the K_BOXES nearest other boxes, nearest start column first, at most MAX_CANDS."""
    rb = [P.where[r[0]][0] for r in R]; me = box_xywh(P.bx[rb[k]][0])
    near = set(sorted(range(len(P.bx)), key=lambda b: (b != rb[k], edge_dist(me, box_xywh(P.bx[b][0]))))[:K_BOXES + 1])
    ex, ey = P.col_xy(R[k][-1])

    def d(q):
        sx, sy = P.col_xy(R[q][0]); dx = ex - sx
        return (dx if dx > 0 else 2 * -dx) + 0.5 * abs(sy - ey)
    return sorted((q for q in range(len(R)) if q != k and rb[q] in near), key=d)[:MAX_CANDS]


# ---------- the question ----------
QUESTION = ("Two stretches of OCR text from one newspaper page (printed vertical columns, each read top to bottom, "
            "columns right to left).\n{a}\n{b}\nIs B read right after A, i.e. does the same article flow directly "
            "from the end of A into the start of B? (A headline followed by its own body text counts as yes.) "
            "Answer yes or no.")


def prompt(P, xs, ys, v, same_box_offset=None):
    """xs: line ids ending at A's last column (in reading order); ys: line ids starting at B's first column."""
    sem, geo = v in ('P1', 'P3'), v in ('P2', 'P3')
    xs = xs[-2:] if sem else xs[-1:]; ys = ys[:2] if sem else ys[:1]
    L = P.L; ka = P.where[xs[-1]][0]; kb = P.where[ys[0]][0]
    a = ['A (ends with its last column):']
    if geo:
        a[0] = f'A (ends with its last column; box: {P.box_desc(ka)}):'
    for i in xs:
        a.append((f'  [{P.col_desc(i)}] ' if geo else '  ') + L[i])
    if geo:
        if kb == ka:
            off = same_box_offset if same_box_offset is not None else P.where[ys[0]][1] - P.where[xs[-1]][1]
            where = f'same box, {abs(off)} column{"s" if abs(off) != 1 else ""} {"after" if off > 0 else "before"} the end of A'
        else:
            where = P.relation(ka, kb) + f'; box: {P.box_desc(kb)}'
        b = [f'B (starts with its first column; {where}):']
    else:
        b = ['B (starts with its first column):']
    for i in ys:
        b.append((f'  [{P.col_desc(i)}] ' if geo else '  ') + L[i])
    return QUESTION.format(a='\n'.join(a), b='\n'.join(b))


def boundary_q(P, i, v):
    k, pos = P.where[i]; ids = P.bx[k][1]
    xs = ids[max(0, pos - 1):pos + 1]; ys = ids[pos + 1:pos + 3]
    return prompt(P, xs, ys, v)


def successor_q(P, R, k, q, v):
    return prompt(P, R[k], R[q], v)


# ---------- teacher labels ----------
def groups_of(raw, n):
    m = re.search(r'\{.*\}', raw, re.S)
    g = json.loads(m.group(0))['groups']
    return [[i for i in grp if isinstance(i, int) and 0 <= i < n] for grp in g]


def teacher_pages(kit=KIT):
    """[(fold, page id, Page, succ)] from Claude's dev groupings."""
    out = []
    for j in map(json.loads, open(os.path.join(kit, 'data/newspaper/claude_groups_dev.jsonl'))):
        for sid, p in j['pages'].items():
            P = Page(p['lines'], p['boxes'])
            out.append((j['fold'], sid, P, S.labels(groups_of(p['raw'], len(P.L)), len(P.L))))
    return out


def issue(fold):
    return fold.split('_')[1]


def make_split(pages):
    size = defaultdict(int)
    for fold, _, P, _ in pages:
        size[issue(fold)] += len(P.L)
    half, tot = {}, [0, 0]
    for iss in sorted(size, key=lambda s: -size[s]):
        h = 0 if tot[0] <= tot[1] else 1; half[iss] = h; tot[h] += size[iss]
    return half, tot


def training_items(fold, sid, P, succ, rng):
    """(kind, spec, target). Boundary: every in-box pair. Successor (gold runs): the positive when present, the
    NEG_NEAR nearest negatives and NEG_RAND random ones; runs whose article ends get NEG_END nearest negatives."""
    items = []
    for i in range(len(P.L) - 1):
        if P.B[i] == P.B[i + 1]:
            items.append(('b', i, 'yes' if succ[i] == i + 1 else 'no'))
    R = runs_from(P, lambda i: succ[i] == i + 1)
    for k, r in enumerate(R):
        c = candidates(P, R, k); s = succ[r[-1]]
        pos = [q for q in c if R[q][0] == s]
        neg = [q for q in c if R[q][0] != s]
        if pos:
            items.append(('s', (k, pos[0]), 'yes'))
            pick = neg[:NEG_NEAR] + (rng.sample(neg[NEG_NEAR:], min(NEG_RAND, len(neg) - NEG_NEAR)) if len(neg) > NEG_NEAR else [])
        else:
            pick = neg[:NEG_END]
        items += [('s', (k, q), 'no') for q in pick]
    return R, items


def main():
    out = sys.argv[2]
    pages = teacher_pages(os.path.abspath(sys.argv[1]))
    half, tot = make_split(pages)
    os.makedirs(out, exist_ok=True)
    json.dump({'issue_half': half, 'lines_per_half': tot}, open(os.path.join(out, 'split.json'), 'w'), indent=1)
    rng = random.Random(0)
    per = []
    for fold, sid, P, succ in pages:
        R, items = training_items(fold, sid, P, succ, rng)
        per.append((fold, P, R, items))
    for cv in (0, 1):
        rows = [(P, R, it) for fold, P, R, items in per if half[issue(fold)] != cv for it in items]
        b = [x for x in rows if x[2][0] == 'b']                   # balance boundary yes/no like the kit
        by, bn = [x for x in b if x[2][2] == 'yes'], [x for x in b if x[2][2] == 'no']
        keep = bn + rng.sample(by, min(len(by), len(bn))) + [x for x in rows if x[2][0] == 's']
        rng.shuffle(keep)
        for v in (sys.argv[3].split(',') if len(sys.argv) > 3 else VARIANTS):
            with open(os.path.join(out, f'train_{v}_cv{cv}.jsonl'), 'w') as f:
                for P, R, (kind, spec, t) in keep:
                    u = boundary_q(P, spec, v) if kind == 'b' else successor_q(P, R, spec[0], spec[1], v)
                    f.write(json.dumps({'system': SYSTEM, 'user': u, 'target': t}, ensure_ascii=False) + '\n')
        sy = sum(1 for x in keep if x[2][0] == 's' and x[2][2] == 'yes')
        print(f'cv{cv} train rows {len(keep)}: boundary {len(bn)} yes + {len(bn)} no; successor {sy} yes + '
              f'{sum(1 for x in keep if x[2][0] == "s") - sy} no')
    print('split lines', tot, half)


if __name__ == '__main__':
    main()
