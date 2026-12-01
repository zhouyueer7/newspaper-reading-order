"""ECPO human visual ground truth (JB-visualGT: article / additional / advertisement / image rectangles on the original
scans) -> ChurroIR fold layouts in our page images' 0-1000 frame, for an ORACLE-layout upper bound and as teaching
targets. The scan-to-image scale is fitted per fold by matching the human boxes to Claude's survey boxes (max mean IoU).
    python ecpo/human_layout.py --split test --out preds/ecpo/layout_human_test.jsonl
"""
import argparse, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'dsl'))
from PIL import Image
import churroir as G  # noqa: E402
from agent_ecpo import PAGES  # noqa: E402

VGT = os.path.join(HERE, '..', 'data', 'ecpo_visual_gt')
KIND = {'article': 'article', 'additional': 'other', 'advertisement': 'advert', 'image': 'image'}


def rects(path):
    out = []
    for it in json.load(open(path))['items']:
        body = (it.get('body') or [{}])[0]
        name = (body.get('value') or {}).get('name', 'other') if isinstance(body.get('value'), dict) else 'other'
        for t in it['target']:
            v = t['selector']['value']
            mx = re.search(r'matrix\(([^)]*)\)', v); pts = re.search(r'points="([^"]*)"', v)
            if not (mx and pts):
                continue
            a, b, c, d, e, f = map(float, mx.group(1).split())
            P = [tuple(map(float, p.split(','))) for p in pts.group(1).split()]
            X = [a * x + c * y + e for x, y in P]; Y = [b * x + d * y + f for x, y in P]
            out.append((KIND.get(name, 'other'), min(X), min(Y), max(X), max(Y)))
    return out


def iou(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = ix * iy; u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter
    return inter / u if u > 0 else 0


def fit_scale(R, ref, W, H):
    """ref: Claude zone boxes in px (x0,y0,x1,y1). Returns k (scan px per image px) maximising coverage IoU."""
    best = (0, 1.0)
    for k in [1.0 + 0.01 * i for i in range(301)]:
        hb = [(x0 / k, y0 / k, x1 / k, y1 / k) for _, x0, y0, x1, y1 in R]
        if max(b[2] for b in hb) > W * 1.02 or max(b[3] for b in hb) > H * 1.02:
            continue
        s = sum(max((iou(h, c) for c in ref), default=0) for h in hb) / len(hb)
        best = max(best, (s, k))
    return best[1], best[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--split', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    claude = {}
    if a.split == 'train':      # extra CHURRO-DS train folds: Claude fold surveys from teach_layouts.py
        for j in map(json.loads, open(os.path.join(HERE, '..', 'preds/ecpo/claude_layout_train.jsonl'))):
            claude[j['fold']] = j['survey']
    for f in [f'preds/ecpo/agent_{a.split}.jsonl', f'preds/ecpo/agent_{a.split}_v2.jsonl']:
        p = os.path.join(HERE, '..', f)
        if os.path.exists(p):
            for j in map(json.loads, open(p)):
                s = [c['answer'] for c in j['calls'] if c['step'] == 'survey']
                if s:
                    claude.setdefault(j['fold'], s[0])
    folds = ([f for s, f in json.load(open(os.path.join(HERE, '..', 'data/ecpo_churro/complete_folds.json'))) if s == a.split]
             if a.split != 'train' else sorted(claude))
    n = 0
    with open(a.out, 'w') as fo:
        for fold in folds:
            g = glob.glob(os.path.join(VGT, fold + '.json')) or glob.glob(os.path.join(VGT, fold.replace('to', '+') + '.json'))
            g = [x for x in g if os.path.getsize(x) > 100]
            if not g or fold not in claude:
                print('no visual GT / survey for', fold); continue
            R = rects(g[0])
            ip = (os.path.join(PAGES, f"{a.split}_ecpo_{fold.replace('to', '+')}.jpg") if a.split != 'train' else
                  os.path.join(HERE, '..', 'data/ecpo_extra', f"train_ecpo_{fold.replace('to', '+')}.jpg"))
            im = Image.open(ip); W, H = im.size
            cd = G.parse(claude[fold]); ref = []
            for s in cd.pages:
                for z in s.zones:
                    if 'box' in z.attrs:
                        x, y, w, h = map(float, z.attrs['box'].split(','))
                        ref.append((x / 1000 * W, y / 1000 * H, (x + w) / 1000 * W, (y + h) / 1000 * H))
            k, fit = fit_scale(R, ref, W, H)
            # one surface per Claude surface (page); each human rect goes to the surface containing its centre
            surfs = [(s.id, [float(v) for v in s.attrs['box'].split(',')]) for s in cd.pages if 'box' in s.attrs]
            doc = G.Doc(fold, 'newspaper', {}, [])
            byid = {}
            for sid, (sx, sy, sw, sh) in surfs:
                S = G.Surface(sid, [], {'box': f'{sx:.0f},{sy:.0f},{sw:.0f},{sh:.0f}'}); doc.pages.append(S); byid[sid] = (S, sx, sw)
            if not doc.pages:
                continue
            # reading order inside a page: columns of the vertical-rl press -> right to left, then top to bottom
            items = []
            for kind, x0, y0, x1, y1 in R:
                bx = [x0 / k / W * 1000, y0 / k / H * 1000, (x1 - x0) / k / W * 1000, (y1 - y0) / k / H * 1000]
                cx = bx[0] + bx[2] / 2
                sid = next((sid for sid, (sx, sy, sw, sh) in surfs if sx <= cx <= sx + sw), surfs[0][0])
                items.append((sid, -round((bx[0] + bx[2]) / 25), bx[1], kind, bx))
            for i, (sid, _, _, kind, bx) in enumerate(sorted(items)):
                S = byid[sid][0]
                S.zones.append(G.Zone(f'H{i + 1}', kind, [], {'box': ','.join(f'{v:.0f}' for v in bx)}))
            fo.write(json.dumps({"fold": fold, "image": os.path.abspath(ip), "cir": G.dump(doc), "scale": k, "fit_iou": round(fit, 3), "rects": len(R)}, ensure_ascii=False) + '\n')
            print(fold, 'rects', len(R), 'scale', k, 'fit', round(fit, 3)); n += 1
    print('wrote', n)


if __name__ == '__main__':
    main()
