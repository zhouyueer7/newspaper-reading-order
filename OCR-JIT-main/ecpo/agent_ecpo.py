"""The newspaper agent (teacher): survey the fold's layout at low resolution, then read every zone at full resolution,
and assemble one ChurroIR document.

    LITELLM_KEY=... python ecpo/agent_ecpo.py --split dev --limit 2 --out preds/ecpo/agent_dev.jsonl

  1 SURVEY  the whole fold, downscaled: zones with boxes (0-1000 coordinates of the fold image), kind, reading order,
            units (articles that span zones), continuations - ChurroIR without the body text (titles only)
  2 READ    every zone cropped at native resolution (+ a small margin), transcribed line by line
  3 ASSEMBLE  the zone readings go into the survey's ChurroIR (block/line statements per zone)

Every call is saved (survey answer, each zone answer, usage) so the run is also training data for the student.
"""
import argparse, base64, concurrent.futures as cf, io, json, os, re, sys, time, urllib.request

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'dsl'))
import churroir as G  # noqa: E402

URL = 'https://azureopenai.genie.stanford.edu/v1/chat/completions'
PAGES = os.path.join(HERE, '..', 'data', 'ecpo_churro', 'pages')
PRICE = (4e-6, 2e-5)

SURVEY = """This is one fold (two facing pages, sometimes with the narrow strip between them) of the Shanghai newspaper
Jingbao 晶報, shown at reduced resolution. Do NOT transcribe the body text. Give the LAYOUT in ChurroIR:

  churroir 0.2
  doc fold profile=newspaper
  surface S1 kind=page side=right box=x,y,w,h mode=vertical-rl dir=rtl     # the right-hand page first
  zone Z1 kind=article|advert|image|margin|head|table|other box=x,y,w,h [mode=horizontal-tb dir=rtl]
    block B1 role=title
      line L1 "<the headline, if large enough to read>"
  ...
  surface S2 kind=page side=left box=...       # then the left-hand page; kind=fold-middle for a strip between pages
  order S1: Z1 Z2 ...                          # reading order of the zones on each surface
  unit A1 kind=article zones=S1.Z3[,S1.Z7]     # one unit per printed item; an item split over zones lists them all
  rel continues S1.Z3 -> S1.Z7                 # only where an item continues in another zone

Boxes are x,y,w,h in a 0-1000 coordinate frame of the WHOLE image (x to the right, y down). A zone is one printed
item or one rectangular part of an item; cover every printed text on the fold with zones (margins and the dates/page
numbers too), and keep zones from overlapping. Every zone belongs to exactly one unit; every zone appears in its
surface's order. Return only ChurroIR."""

PAGE_SURVEY = """This is ONE PAGE (or the central strip) of a fold of the Shanghai newspaper Jingbao 晶報. Do NOT transcribe
the body text. Give its LAYOUT in ChurroIR, finely: one zone per printed item - each article, each advertisement
box, each image, the page-head strip, each margin note - and split an item into several zones when it is not one
rectangle. Use this exact form:

  churroir 0.2
  doc page profile=newspaper
  surface S1 kind=page mode=vertical-rl dir=rtl
  zone Z1 kind=article|advert|image|margin|head|table|other box=x,y,w,h [mode=horizontal-tb dir=rtl]
    block B1 role=title
      line L1 "<the headline, if large enough to read>"
  order S1: Z1 Z2 ...
  unit A1 kind=article zones=S1.Z3[,S1.Z7]
  rel continues S1.Z3 -> S1.Z7

Boxes are x,y,w,h in a 0-1000 frame of THIS image. Cover every printed text; zones must not overlap. Every zone
belongs to one unit and appears in the order. Return only ChurroIR."""

READ = """This is one printed item (or part of one) cropped from the Shanghai newspaper Jingbao 晶報. Transcribe ALL its
printed text exactly (traditional characters, original punctuation). Vertical columns read top to bottom, right to
left; horizontal headings may read right to left. One printed line (column) per output line, starting with the
RIGHTMOST column and moving left. Write □ for a character that is cut off by the crop edge or illegible. Return only the
transcription."""


def b64(im, max_side=None):
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def call(prompt, img, max_tokens):
    body = {"model": "claude-opus-5-5", "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}},
                                                      {"type": "text", "text": prompt}]}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['LITELLM_KEY']}",
                                          "Content-Type": "application/json"})
    for attempt in range(5):
        try:
            d = json.load(urllib.request.urlopen(req, timeout=1800))
            if d['choices'][0].get('finish_reason') == 'content_filter' and attempt < 4:
                time.sleep(30)
                continue
            return d
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(20 * 2 ** attempt)
    raise RuntimeError(err)


def cost(u):
    return (u.get('prompt_tokens', 0) * PRICE[0] + u.get('completion_tokens', 0) * PRICE[1]) if u else 0.0


def box_px(box, W, H, pad=0.012):
    x, y, w, h = [float(v) for v in box.split(',')]
    x0, y0 = max(0, (x / 1000 - pad) * W), max(0, (y / 1000 - pad) * H)
    x1, y1 = min(W, ((x + w) / 1000 + pad) * W), min(H, ((y + h) / 1000 + pad) * H)
    return int(x0), int(y0), int(x1), int(y1)


def _ask(prompt, img, rec, step, max_tokens=16000):
    d = call(prompt, img, max_tokens)
    ans = (d['choices'][0]['message'].get('content') or '').strip().strip('`')
    ans = ans[ans.find('churroir'):] if 'churroir' in ans else ans
    rec["calls"].append({"step": step, "answer": ans, "usage": d.get('usage'), "finish": d['choices'][0].get('finish_reason')})
    rec["usd"] += cost(d.get('usage'))
    return ans


def refine_pages(im, doc, rec):
    """Level 2: re-survey every page from its own crop (more pixels per character -> finer zones); zone boxes are
    mapped back into the fold's 0-1000 frame. A page whose re-survey fails keeps its level-1 zones."""
    W, H = im.size
    for s in doc.pages:
        if 'box' not in s.attrs:
            continue
        try:
            x0, y0, x1, y1 = box_px(s.attrs['box'], W, H, pad=0.005)
        except ValueError:
            continue
        crop = im.crop((x0, y0, x1, y1))
        ans = _ask(PAGE_SURVEY, b64(crop, 1568), rec, f"page_survey {s.id}")
        try:
            sub = G.parse(ans)
        except Exception:  # noqa: BLE001
            continue
        if not sub.pages or not sub.pages[0].zones:
            continue
        sp = sub.pages[0]
        cw, ch = x1 - x0, y1 - y0
        new = []
        for k, z in enumerate(sp.zones, 1):
            z.id = f'Z{k}'
            if 'box' in z.attrs:
                try:
                    bx, by, bw, bh = [float(v) for v in z.attrs['box'].split(',')]
                except ValueError:
                    continue
                fx, fy = (x0 + bx / 1000 * cw) / W * 1000, (y0 + by / 1000 * ch) / H * 1000
                z.attrs['box'] = f'{fx:.0f},{fy:.0f},{bw / 1000 * cw / W * 1000:.0f},{bh / 1000 * ch / H * 1000:.0f}'
            new.append(z)
        ren = {old.id: f'Z{k}' for k, old in enumerate(sp.zones, 1)}
        s.zones = new
        doc.orders[s.id] = [ren.get(z, z) for z in sub.orders.get(sp.id, [z.id for z in new])]
        doc.units = [u for u in doc.units if not any(m.startswith(s.id + '.') for m in u.members)]
        for u in sub.units:
            doc.units.append(G.Unit(f'{s.id}{u.id}', u.kind, [m.replace(sp.id + '.', s.id + '.') for m in u.members], u.attrs))
        doc.rels = [r for r in doc.rels if not r.src.addr.startswith(s.id + '.')]
        for r in sub.rels:
            r.src.addr, r.dst.addr = r.src.addr.replace(sp.id + '.', s.id + '.'), r.dst.addr.replace(sp.id + '.', s.id + '.')
            doc.rels.append(r)
    return doc


def coverage_zones(im, doc, min_px=2500):
    """The coverage guard: printed ink that no zone box covers becomes extra zones (kind=other), so nothing on the
    page goes unread because the survey missed it. Pure pixels, no model call."""
    import numpy as np
    from scipy import ndimage
    W, H = im.size
    q = 4
    g = np.asarray(im.convert('L').resize((W // q, H // q)), dtype=np.float32)
    ink = g < 110
    cov = np.zeros_like(ink)
    for s in doc.pages:
        for z in s.zones:
            if 'box' in z.attrs:
                try:
                    x0, y0, x1, y1 = box_px(z.attrs['box'], W, H, pad=0.004)
                except ValueError:
                    continue
                cov[y0 // q:y1 // q + 1, x0 // q:x1 // q + 1] = True
    miss = ndimage.binary_dilation(ink & ~cov, iterations=6)
    lab, n = ndimage.label(miss)
    added = 0
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        area = int((ink[sl] & (lab[sl] == i) & ~cov[sl]).sum()) * q * q
        if area < min_px:
            continue
        y0, y1, x0, x1 = sl[0].start * q, sl[0].stop * q, sl[1].start * q, sl[1].stop * q
        cx = (x0 + x1) / 2 / W * 1000
        surf = next((s for s in doc.pages if 'box' in s.attrs and
                     float(s.attrs['box'].split(',')[0]) <= cx <= sum(map(float, s.attrs['box'].split(',')[0:3:2]))),
                    doc.pages[0] if doc.pages else None)
        if surf is None:
            continue
        zid = f'Z{len(surf.zones) + 1}c'
        surf.zones.append(G.Zone(zid, 'other', attrs={"box": f'{x0 / W * 1000:.0f},{y0 / H * 1000:.0f},'
                                                          f'{(x1 - x0) / W * 1000:.0f},{(y1 - y0) / H * 1000:.0f}',
                                                     "found_by": "coverage"}))
        doc.orders.setdefault(surf.id, []).append(zid)
        doc.units.append(G.Unit(f'C{surf.id}{zid}', 'other', [f'{surf.id}.{zid}']))
        added += 1
    return added


def run_fold(fold, split, outdir, two_level=False, coverage=False):
    im = Image.open(os.path.join(PAGES, f"{split}_ecpo_{fold.replace('to', '+')}.jpg")).convert('RGB')
    W, H = im.size
    rec = {"fold": fold, "calls": [], "usd": 0.0}
    d = call(SURVEY, b64(im, 1568), 16000)
    survey = (d['choices'][0]['message'].get('content') or '').strip().strip('`')
    survey = survey[survey.find('churroir'):] if 'churroir' in survey else survey
    rec["calls"].append({"step": "survey", "answer": survey, "usage": d.get('usage'),
                         "finish": d['choices'][0].get('finish_reason')})
    rec["usd"] += cost(d.get('usage'))
    try:
        doc = G.parse(survey)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"survey unparseable: {e}"
        return rec
    if two_level:
        doc = refine_pages(im, doc, rec)
    if coverage:
        rec["coverage_zones"] = coverage_zones(im, doc)
    os.makedirs(outdir, exist_ok=True)
    jobs = []
    for s in doc.pages:
        for z in s.zones:
            if 'box' not in z.attrs or z.kind == 'image':
                continue
            try:
                x0, y0, x1, y1 = box_px(z.attrs['box'], W, H)
            except ValueError:
                continue
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            path = os.path.join(outdir, f"{fold}__{s.id}{z.id}.jpg")
            im.crop((x0, y0, x1, y1)).save(path, quality=92)
            jobs.append((s, z, path, [x0, y0, x1, y1]))

    def read(job):
        s, z, path, bx = job
        d = call(READ, b64(Image.open(path), 1568), 8000)
        return job, d

    with cf.ThreadPoolExecutor(6) as ex:
        for (s, z, path, bx), d in ex.map(read, jobs):
            txt = (d['choices'][0]['message'].get('content') or '').strip().strip('`')
            rec["calls"].append({"step": "read", "zone": f"{s.id}.{z.id}", "crop": path, "box_px": bx,
                                 "answer": txt, "usage": d.get('usage'), "finish": d['choices'][0].get('finish_reason')})
            rec["usd"] += cost(d.get('usage'))
            lines = [l.strip() for l in txt.splitlines() if l.strip()]
            title = [b for b in z.blocks if b.role == 'title']
            z.blocks = title[:1] + [G.Block('B9', 'body', [G.Line(f'L{i}', t) for i, t in enumerate(lines, 1)])]
            if title and lines and title[0].lines and lines[0].startswith(title[0].lines[0].text[:2]):
                z.blocks = z.blocks[1:]          # the reading already contains the headline
    rec["cir"] = G.dump(doc)
    rec["text"] = G.text_of(doc, '\n')
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='dev')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--budget', type=float, default=10.0)
    ap.add_argument('--two-level', action='store_true', help='re-survey each page from its own crop (finer zones)')
    ap.add_argument('--coverage', action='store_true', help='read printed ink that no zone covers as extra zones')
    a = ap.parse_args()
    folds = [f for s, f in json.load(open(os.path.join(HERE, '..', 'data', 'ecpo_churro', 'complete_folds.json')))
             if s == a.split]
    if a.limit:
        folds = folds[:a.limit]
    done = {}
    if os.path.exists(a.out):
        done = {j['fold']: j['usd'] for j in map(json.loads, open(a.out))}
    spent = sum(done.values())
    for fold in folds:
        if fold in done:
            continue
        if spent >= a.budget:
            print('budget reached'); break
        rec = run_fold(fold, a.split, os.path.join(os.path.dirname(a.out), 'agent_crops' + ('_v2' if a.two_level else '')),
                       two_level=a.two_level, coverage=a.coverage)
        spent += rec['usd']
        with open(a.out, 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        n = sum(1 for c in rec['calls'] if c['step'] == 'read')
        print(fold, f"zones read {n}", f"${rec['usd']:.2f}", f"total ${spent:.2f}", rec.get('error', ''), flush=True)


if __name__ == '__main__':
    main()
