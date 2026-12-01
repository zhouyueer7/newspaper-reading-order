"""Backward multiple choice (2026-11-13): for run q, "which candidate is read right BEFORE q's start?" Options = the
runs k whose forward ranker pool holds q, best forward ranker score first (top 8), always including q-1; Z = q starts
an article (or its predecessor is not offered). Same page crop as the forward image items. Gold from Claude
(LABELS=claude_own): the run whose last line's successor is q's first line.
The backward view is a second, partly independent judgement of each edge k->q; edge2 gets it as features (BACK=tag).
Item fields: q, cands, gold, user, img; 'k' = q-2 only so geo_mc's printout counts q-1 as the box-order option.
    build (CPU): python ../analysis/geo_mcb.py build runs/geo_out_x DST          (items_cv{0,1}, traindev_cv{0,1})
    test (CPU):  python ../analysis/geo_mcb.py test runs/geo_test DST            (items_cv2)
    infer: geo_mc.py infer DST --cv N ... (same letters A-H + Z)
"""
import json, os, random, sys
os.environ.setdefault('LABELS', 'claude_own')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_pairs as G, human_labels as H, vl_items as VL   # noqa: E402

N_OPT = 8; LET = 'ABCDEFGH'; SCTX = 4; ECTX = 4
Q = ("OCR text from one newspaper page (vertical columns read top to bottom, columns right to left; □ = unreadable).\n"
     "Below is the START of a stretch of text (its first columns), then {n} candidate stretches (their last columns) "
     "that might come right before it. Which candidate is read right before it, i.e. the same article flows from that "
     "candidate's end into this start (a headline followed by its own body text also counts)? If none of them does "
     "(this start begins an article, or its text comes from elsewhere), answer Z. Answer with one letter.\n\n"
     "START:\n{s}\n\n{opts}\nZ: none of these")


def rel(P, R, k, q):
    a = R[k][-1]; b = R[q][0]; ka, pa = P.where[a]; kb, pb = P.where[b]
    if ka == kb:
        off = pa - pb
        return f'same box, {abs(off)} column{"s" if abs(off) != 1 else ""} {"after" if off > 0 else "before"} the start'
    return P.relation(kb, ka)


def item(P, R, q, cands):
    kb, pos = P.where[R[q][0]]; ids = P.bx[kb][1][pos:pos + SCTX]
    S = '\n'.join(f'  [{P.col_desc(i)}]{"·" if i not in R[q] else ""} {P.L[i]}' for i in ids)
    opts = []
    for j, k in enumerate(cands):
        ka, pa = P.where[R[k][-1]]; ys = P.bx[ka][1][max(0, pa - ECTX + 1):pa + 1]
        opts.append(f'{LET[j]} ({rel(P, R, k, q)}):\n' + '\n'.join(f'  [{P.col_desc(i)}] {P.L[i]}' for i in ys))
    return VL.NOTE.replace('END stretch', 'START stretch') + Q.format(n=len(cands), s=S, opts='\n'.join(opts))


def spec(P, R, q, cands, fold):
    boxes = {P.where[R[q][0]][0]} | {P.where[R[k][-1]][0] for k in cands}
    xs = [G.box_xywh(P.bx[b][0]) for b in boxes]; m = 15
    crop = [max(0, min(x for x, _, _, _ in xs) - m), max(0, min(y for _, y, _, _ in xs) - m),
            min(1000, max(x + w for x, _, w, _ in xs) + m), min(1000, max(y + h for _, y, _, h in xs) + m)]
    return {'fold': fold, 'crop': crop, 'end': [0, 0, 0, 0], 'cands': []}


def build(src, dst, cvs, labels=True):
    os.makedirs(dst, exist_ok=True); rng = random.Random(0)
    for cv in cvs:
        rk = json.load(open(os.path.join(src, f'rank_cv{cv}_co.json'))); op = json.load(open(os.path.join(src, f'open_P1_cv{cv}.json')))
        items, dev = [], []
        nz = nd = nbox = 0
        for pi, (rp, pg) in enumerate(zip(rk, op)):
            P = G.Page(pg['lines'], pg['boxes']); R = rp['runs']; first = {r[0]: k for k, r in enumerate(R)}
            pred = {}
            for ks, c in rp['cands'].items():
                for q, s in c:
                    pred.setdefault(q, []).append((s, int(ks)))
            gp = {}
            if labels:
                hs, _ = H.human_succ(pg['fold'], P.L)
                for k, r in enumerate(R):
                    if hs[r[-1]] is not None and first.get(hs[r[-1]]) is not None:
                        gp[first[hs[r[-1]]]] = k
            for q in range(len(R)):
                c = [k for _, k in sorted(pred.get(q, []), reverse=True) if k != q][:N_OPT]
                if q > 0 and q - 1 not in c:
                    c = c[:N_OPT - 1] + [q - 1]
                if not c:
                    continue
                gold = None
                if labels and H.key_of(pg['fold'], P.L[R[q][0]]) is not None:
                    g = gp.get(q); gold = LET[c.index(g)] if g in c else 'Z'
                u = item(P, R, q, c)
                it = {'page': pi, 'q': q, 'k': q - 2, 'cands': c, 'gold': gold, 'user': u, 'img': spec(P, R, q, c, pg['fold'])}
                items.append(it)
                if gold == 'Z':
                    nz += 1
                elif gold is not None:
                    nbox += c[LET.index(gold)] == q - 1
                    if c[LET.index(gold)] != q - 1:
                        nd += 1; dev.append({'system': G.SYSTEM, 'user': u, 'target': gold, 'img': it['img']})
        with open(os.path.join(dst, f'items_cv{cv}.jsonl'), 'w') as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
        if labels:
            rng.shuffle(dev)
            with open(os.path.join(dst, f'traindev_cv{cv}.jsonl'), 'w') as f:
                for t in dev:
                    f.write(json.dumps(t, ensure_ascii=False) + '\n')
        print(f'cv{cv}: items {len(items)} | gold Z {nz}, box-order pred {nbox}, deviation pred {nd} (= training items)', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build(sys.argv[2], sys.argv[3], (0, 1))
    else:
        build(sys.argv[2], sys.argv[3], (2,), labels=False)
