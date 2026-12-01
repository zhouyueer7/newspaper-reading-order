"""Score readings of ECPO Jingbao folds against the human-keyed ground truth (as ChurroIR, data/ecpo_cir).

    python ecpo/eval_ecpo.py preds.jsonl [...]     # each line: {"fold": "jb_3800_1939-04-26_0001to0004",
                                                   #             "text": "...", "cir": "<ChurroIR text, optional>"}

Two axes, so recognition and layout failures can be told apart:
  recognition  Han-character multiset F1 - order-free: did the reader see the right characters at all?
  order        1 - normalised Levenshtein over Han characters in the reader's own order vs the ground truth's
               reading order (CHURRO's metric, minus markup and punctuation noise)
and, when the reading is ChurroIR, a layout score:
  articles     share of ground-truth article units whose characters a single predicted unit recovers
               (Han multiset recall >= 0.5), and the order score inside matched articles.
"""
import collections, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dsl'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import churroir as G  # noqa: E402
from common import editdistance  # noqa: E402

GT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'ecpo_cir')
HAN = re.compile(r'[㐀-䶿一-鿿豈-﫿\U00020000-\U0002ffff]')


def han(s):
    return ''.join(HAN.findall(s or ''))


def f1(pred, gold):
    p, g = collections.Counter(pred), collections.Counter(gold)
    inter = sum((p & g).values())
    if not p or not g:
        return 0.0, 0.0, 0.0
    pr, rc = inter / sum(p.values()), inter / sum(g.values())
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def nls(pred, gold):
    if not gold:
        return 1.0 if not pred else 0.0
    return max(0.0, 1 - editdistance.eval(pred, gold) / max(len(pred), len(gold)))


def unit_texts(doc):
    ix = doc.index()
    out = {}
    for u in doc.units:
        parts = []
        for m in u.members:
            node = ix.get(m)
            if isinstance(node, G.Zone):
                parts += [l.text for b in node.blocks for l in b.lines]
            elif isinstance(node, G.Block):
                parts += [l.text for l in node.lines]
        out[u.id] = (u.kind, han(''.join(parts)))
    return out


def article_sequence(p, gt):
    """Order inside articles, ignoring the order BETWEEN articles. For each ground-truth article (>= 20 Han chars),
    find the window of the prediction (length 1.3x the article) sharing the most characters with it, then
      inner     = 1 - normalised edit distance between that window and the article (reading order inside it)
      integrity = shared characters inside the window / shared characters in the whole prediction (kept together?)
    Both are averaged weighted by article length. Needs no article grouping from the system."""
    arts = [a for a in (han(''.join(l.text for b in z.blocks for l in b.lines)) for s in gt.pages for z in s.zones
            if z.kind == 'article') if len(a) >= 20]
    if not arts or not p:
        return None, None
    ws = wi = W = 0
    for a in arts:
        L = max(1, int(len(a) * 1.3)); ca = collections.Counter(a)
        total = sum((collections.Counter(p) & ca).values())
        if total == 0:
            W += len(a); continue
        best, bi, cw = -1, 0, collections.Counter(p[:L])
        for i in range(0, max(1, len(p) - L + 1)):
            if i:
                cw[p[i - 1]] -= 1; cw[p[i + L - 1]] += 1
            if i % 4 == 0 or i == len(p) - L:
                sh = sum((cw & ca).values())
                if sh > best:
                    best, bi = sh, i
        win = p[bi:bi + L]
        ws += nls(win, a) * len(a); wi += best / total * len(a); W += len(a)
    return ws / W, wi / W


def align(gold, pred, k=3):
    """Map gold character positions to prediction positions without assuming the same global order.
    1) k-grams unique in both texts are anchors, extended outward while the texts agree;
    2) remaining gold positions take the occurrence of their k-gram nearest to where their mapped neighbours landed
       (so a repeated phrase matches the copy in the right place), again extended. Returns {gold i: pred j}."""
    from collections import defaultdict
    gi, pi = defaultdict(list), defaultdict(list)
    for i in range(len(gold) - k + 1):
        gi[gold[i:i + k]].append(i)
    for j in range(len(pred) - k + 1):
        pi[pred[j:j + k]].append(j)
    m, used = {}, set()

    def extend(i, j):
        """Grow an anchor in both directions; a single substituted character (the next two agree again) is
        stepped over without mapping it, so misreads do not cut the alignment."""
        a, b = i, j
        while a < len(gold) and b < len(pred) and a not in m and b not in used:
            if gold[a] == pred[b]:
                m[a] = b; used.add(b); a += 1; b += 1
            elif gold[a + 1:a + 3] == pred[b + 1:b + 3] and len(gold[a + 1:a + 3]) == 2:
                a += 1; b += 1
            else:
                break
        a, b = i - 1, j - 1
        while a >= 0 and b >= 0 and a not in m and b not in used:
            if gold[a] == pred[b]:
                m[a] = b; used.add(b); a -= 1; b -= 1
            elif a >= 2 and b >= 2 and gold[a - 2:a] == pred[b - 2:b]:
                a -= 1; b -= 1
            else:
                break

    for g, occ in gi.items():
        if len(occ) == 1 and len(pi.get(g, ())) == 1 and occ[0] not in m:
            extend(occ[0], pi[g][0])
    for i in range(len(gold) - k + 1):
        if i in m or gold[i:i + k] not in pi:
            continue
        near = [m[x] - (x - i) for x in (i - 1, i - 2, i + k, i + k + 1) if x in m]
        cands = [j for j in pi[gold[i:i + k]] if j not in used]
        if not cands:
            continue
        target = sum(near) / len(near) if near else None
        j = min(cands, key=lambda c: abs(c - target)) if target is not None else (cands[0] if len(cands) == 1 else None)
        if j is not None:
            extend(i, j)
    return m


def adjacency(gt, pred):
    """Share of neighbouring character pairs INSIDE each ground-truth block (article zones, else every zone) that are
    neighbours, in the same order, in the prediction. Pairs across block boundaries are never counted, so the order
    of blocks relative to each other does not matter. Also returns the share of gold characters aligned (coverage)."""
    blocks = [han(''.join(l.text for b in z.blocks for l in b.lines)) for s in gt.pages for z in s.zones]
    blocks = [b for b in blocks if len(b) >= 2]
    gold = ''.join(blocks)
    if not gold or not pred:
        return None, None
    m = align(gold, pred)
    ok = tot = pos = 0
    wpieces = wlen = 0
    for b in blocks:
        idx = [i for i in range(pos, pos + len(b)) if i in m]
        runs, cur = [], []
        for i in idx:
            if cur:
                gap_g, gap_p = i - cur[-1], m[i] - m[cur[-1]]
                # same piece if the prediction moves forward by about as much as the gold does (misread or
                # unaligned characters in between do not break a piece); a jump elsewhere or backwards starts one
                if not (1 <= gap_p <= gap_g + 3 + gap_g // 2):
                    runs.append(cur); cur = []
            cur.append(i)
        if cur:
            runs.append(cur)
        pieces = sum(1 for r in runs if len(r) >= 4)               # fragments of < 4 aligned characters are noise
        covered = sum(len(r) for r in runs if len(r) >= 4) / len(b)
        if covered < 0.3:
            pieces = 0                                              # too little aligned to say it was kept together
        for i in range(pos, pos + len(b) - 1):
            tot += 1
            ok += i in m and (i + 1) in m and m[i + 1] == m[i] + 1
        wpieces += len(b) / pieces if pieces else 0.0      # nothing aligned: the article counts as 0
        wlen += len(b)
        pos += len(b)
    adjacency.last_pieces = wpieces / wlen if wlen else None       # length-weighted mean of 1 / pieces
    return ok / tot if tot else None, len(m) / len(gold)


def score_one(fold, text, cir=None):
    gt = G.parse(open(os.path.join(GT_DIR, fold + '.cir'), encoding='utf-8').read())
    g, p = han(G.text_of(gt, '')), han(text)
    pr, rc, f = f1(p, g)
    row = {"fold": fold, "gt_chars": len(g), "pred_chars": len(p), "precision": pr, "recall": rc, "f1": f,
           "order": nls(p, g)}
    adj, cov = adjacency(gt, p)
    if adj is not None:
        row["adjacency"], row["aligned"], row["contiguity"] = adj, cov, adjacency.last_pieces
    if cir:
        try:
            pd = G.parse(cir)
            row["cir_valid"] = not G.validate(pd)
            row["cir_violations"] = len(G.validate(pd))
            gu = {k: v for k, v in unit_texts(gt).items() if v[0] == 'article' and len(v[1]) >= 20}
            pu = [v[1] for v in unit_texts(pd).values() if v[1]]
            hit, inner = 0, []
            for _, gtxt in gu.values():
                best = max(pu, key=lambda t: sum((collections.Counter(t) & collections.Counter(gtxt)).values()),
                           default='')
                r = sum((collections.Counter(best) & collections.Counter(gtxt)).values()) / len(gtxt)
                if r >= 0.5:
                    hit += 1
                    inner.append(nls(best, gtxt))
            row["articles_gt"] = len(gu)
            if gu:   # folds without article units (e.g. all-advert pages) do not enter the article averages
                row["article_recall"] = hit / len(gu)
                row["article_order"] = sum(inner) / len(inner) if inner else 0.0
        except Exception as e:  # noqa: BLE001 - an unparseable IR is a result, not a crash
            row["cir_valid"], row["cir_error"] = False, str(e)[:120]
    return row


def summary(rows):
    keys = ["f1", "precision", "recall", "order", "contiguity", "adjacency", "aligned", "article_recall", "article_order"]
    out = {"folds": len(rows)}
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = round(sum(v) / len(v), 4)
    v = [r.get('cir_valid') for r in rows if 'cir_valid' in r]
    if v:
        out["cir_valid"] = f'{sum(v)}/{len(v)}'
    return out


if __name__ == '__main__':
    for f in sys.argv[1:]:
        rows = [score_one(j['fold'], j.get('text', ''), j.get('cir')) for j in map(json.loads, open(f))]
        print(os.path.basename(f), json.dumps(summary(rows)))


# ---------------------------------------------------------------- layout: zones vs ECPO's human visual GT
def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


KIND_TO_GT = {'article': 'article', 'advert': 'advertisement', 'image': 'image', 'head': 'additional',
              'margin': 'additional', 'other': 'additional', 'table': 'article'}


def layout_score(fold, cir, thr=0.5):
    """Greedy one-to-one matching of predicted zone boxes (0-1000 frame) to GT polygon boxes at IoU >= thr."""
    import visual_gt as VG
    got = VG.aligned(fold)
    if not got:
        return None
    im, P = got
    W, H = im.size
    gt = [(c, (min(x for x, _ in p), min(y for _, y in p), max(x for x, _ in p), max(y for _, y in p))) for c, p in P]
    pred = []
    for s in G.parse(cir).pages:
        for z in s.zones:
            if 'box' in z.attrs:
                x, y, w, h = [float(v) for v in z.attrs['box'].split(',')]
                pred.append((KIND_TO_GT.get(z.kind, 'additional'),
                             (x / 1000 * W, y / 1000 * H, (x + w) / 1000 * W, (y + h) / 1000 * H)))
    pairs = sorted(((_iou(pb, gb), i, j) for i, (_, pb) in enumerate(pred) for j, (_, gb) in enumerate(gt)), reverse=True)
    used_p, used_g, match, kind_ok = set(), set(), 0, 0
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); match += 1
        kind_ok += pred[i][0] == gt[j][0]
    return {"gt_zones": len(gt), "pred_zones": len(pred), "matched": match,
            "zone_precision": match / max(1, len(pred)), "zone_recall": match / max(1, len(gt)),
            "kind_agreement": kind_ok / max(1, match)}
