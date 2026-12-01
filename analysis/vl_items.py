"""Image version of the MC successor items: same items / options / gold as an existing MC dir, plus a page crop.
The crop covers the region boxes of run k's last line and of every candidate's first line (+ margin). On it, run k's
last column is outlined in red and each candidate's first column carries its letter in blue. Positions come from the
region box + column index (geo_pairs.Page.col_xy), so they are approximate; no line detection is used.
    build (CPU): python ../analysis/vl_items.py runs/geo_mc_xc runs/geo_out_x runs/geo_mc_vl /juice2/scr2/nlp/cs224v/yueerz/images
    test items:  python ../analysis/vl_items.py test runs/geo_test_xc runs/geo_test_vl   (items_cv2 + open_P1_cv2, no gold)
    render(spec, images_dir) -> PIL image (used by geo_mc.py infer and vl_sft.py)
"""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MAXSIDE = int(os.environ.get('VL_MAXSIDE', 1280))
MARKS = os.environ.get('VL_MARKS') == '1'   # approximate marks from region boxes: off (they land on the wrong columns)
NOTE = ("The image shows the area of the page around the END stretch and the candidates (find them by their text). "
        "Use the layout too: printed rules, headlines, column direction.\n\n")
_IMG = {}


def render(spec, images_dir):
    f = spec['fold']
    if f not in _IMG:
        if len(_IMG) > 4:
            _IMG.clear()
        _IMG[f] = Image.open(os.path.join(images_dir, f + '.jpg')).convert('RGB')
    im = _IMG[f]; W, H = im.size
    x0, y0, x1, y1 = spec['crop']
    px = lambda x, y: ((x - x0) / 1000 * W, (y - y0) / 1000 * H)   # noqa: E731  0-1000 page frame -> crop pixels
    c = im.crop((int(x0 / 1000 * W), int(y0 / 1000 * H), int(x1 / 1000 * W), int(y1 / 1000 * H))).copy()
    d = ImageDraw.Draw(c)
    if not MARKS:
        s = MAXSIDE / max(c.size)
        return c.resize((max(1, int(c.size[0] * s)), max(1, int(c.size[1] * s)))) if s < 1 else c
    ex0, ey0, ex1, ey1 = spec['end']
    d.rectangle([*px(ex0, ey0), *px(ex1, ey1)], outline=(230, 0, 0), width=4)
    try:
        font = ImageFont.load_default(size=max(18, int(c.size[1] / 40)))
    except TypeError:
        font = ImageFont.load_default()
    for let, cx, cy, cw in spec['cands']:
        a, b = px(cx - cw / 2, cy); a2, _ = px(cx + cw / 2, cy)
        d.rectangle([a, b, a2, b + (a2 - a) * 1.2], outline=(0, 60, 230), width=3)
        d.text((a, max(0, b - (a2 - a) * 1.4)), let, fill=(0, 60, 230), font=font)
    s = MAXSIDE / max(c.size)
    return c.resize((max(1, int(c.size[0] * s)), max(1, int(c.size[1] * s)))) if s < 1 else c


def spec_of(P, R, k, cands, fold, LET):
    import geo_pairs as G
    a = R[k][-1]; boxes = {P.where[a][0]} | {P.where[R[q][0]][0] for q in cands}
    xs = [G.box_xywh(P.bx[b][0]) for b in boxes]
    m = 15
    crop = [max(0, min(x for x, _, _, _ in xs) - m), max(0, min(y for _, y, _, _ in xs) - m),
            min(1000, max(x + w for x, _, w, _ in xs) + m), min(1000, max(y + h for _, y, _, h in xs) + m)]
    kb, _ = P.where[a]; x, y, w, h = G.box_xywh(P.bx[kb][0]); n = len(P.bx[kb][1]); cx, _ = P.col_xy(a)
    end = [cx - w / n / 2, y, cx + w / n / 2, y + h]
    cs = []
    for j, q in enumerate(cands):
        b = R[q][0]; qb, _ = P.where[b]; _, _, qw, _ = G.box_xywh(P.bx[qb][0]); qx, qy = P.col_xy(b)
        cs.append([LET[j], qx, qy, qw / len(P.bx[qb][1])])
    return {'fold': fold, 'crop': crop, 'end': end, 'cands': cs}


if __name__ == '__main__' and sys.argv[1] == 'test':
    import geo_pairs as G, geo_mc as MC
    src, dst = sys.argv[2:4]; os.makedirs(dst, exist_ok=True)
    op = json.load(open(os.path.join(src, 'open_P1_cv2.json'))); Ps = {}
    with open(os.path.join(dst, 'items_cv2.jsonl'), 'w') as f:
        for l in open(os.path.join(src, 'items_cv2.jsonl')):
            it = json.loads(l); pg = op[it['page']]
            P = Ps.setdefault(it['page'], G.Page(pg['lines'], pg['boxes']))
            it['img'] = spec_of(P, pg['runs'], it['k'], it['cands'], pg['fold'], MC.LET); it['user'] = NOTE + it['user']
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    print('test items written to', dst, flush=True)
elif __name__ == '__main__':
    import geo_pairs as G, geo_mc as MC
    src, outd, dst, imgs = sys.argv[1:5]; os.makedirs(dst, exist_ok=True)
    for cv in (0, 1):
        op = json.load(open(os.path.join(outd, f'open_P1_cv{cv}.json')))
        items = [json.loads(l) for l in open(os.path.join(src, f'items_cv{cv}.jsonl'))]
        Ps = {}
        for it in items:
            pg = op[it['page']]
            P = Ps.setdefault(it['page'], G.Page(pg['lines'], pg['boxes']))
            it['img'] = spec_of(P, pg['runs'], it['k'], it['cands'], pg['fold'], MC.LET)
            it['user'] = NOTE + it['user']
        with open(os.path.join(dst, f'items_cv{cv}.jsonl'), 'w') as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
        by_user = {it['user'][len(NOTE):]: it for it in items}
        for name in ('traindev', 'train'):
            p = os.path.join(src, f'{name}_cv{cv}.jsonl')
            if not os.path.exists(p):
                continue
            with open(os.path.join(dst, f'{name}_cv{cv}.jsonl'), 'w') as f:
                for t in map(json.loads, open(p)):
                    it = by_user.get(t['user'])
                    if it is not None:
                        f.write(json.dumps(dict(t, user=it['user'], img=it['img']), ensure_ascii=False) + '\n')
        os.makedirs(os.path.join(dst, 'preview'), exist_ok=True)
        dev = [x for x in items if x['gold'] not in (None, 'Z') and x['cands'][MC.LET.index(x['gold'])] != x['k'] + 1][:4]
        for j, it in enumerate(dev):
            render(it['img'], imgs).save(os.path.join(dst, 'preview', f'cv{cv}_{j}_gold{it["gold"]}.jpg'))
        print(f'cv{cv}: items {len(items)} written to {dst}', flush=True)
