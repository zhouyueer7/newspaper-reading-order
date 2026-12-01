"""Data for the interactive viewer (demo/viewer/index.html): how every system reads every human-labelled text block of
the 23 test spreads. Writes demo/viewer/data.js. Human labels are used only for display and scoring.

Systems: human order, box order, the kit's baseline student, the three AI-engineer setups (their final test outputs),
ours (replayed from demo/data/pred_best.json) and Claude. Every system outputs the same OCR lines in a new order, so each
output line is mapped back to its input line (k-th copy of a repeated line -> k-th copy in the input).

    cd OCR-JIT-main && LABELS=human TRANSFER=align python ../demo/build_viewer.py SOLO.jsonl HINT.jsonl CODEX.jsonl
(needs opencc for the label transfer; SOLO/HINT/CODEX = the agents' final test predictions, {"fold", "text"} per line)
"""
import json, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(ROOT, 'analysis')); sys.path.insert(0, HERE)
os.environ.setdefault('LABELS', 'human'); os.environ.setdefault('TRANSFER', 'align')
import geo_pairs as G, human_labels as H, replay as RP   # noqa: E402
C2 = RP.C2
KITD = os.path.join(ROOT, 'OCR-JIT-main', 'data', 'newspaper')
MIN_LINES = 8
FEATURED = [(1, 'jb_3795_1939-04-21_0002to0003', '臨城少婦'), (2, 'jb_0129_1920-04-03_0002to0003', '美之於人'),
            (3, 'jb_1332_1930-04-30_0002to0003', '姓氏葛藤'), (4, 'jb_1323_1930-04-03_0002to0003', '蔣主席於'),
            (5, 'jb_0131_1920-04-09_0002to0003', '寫飛放下')]   # five featured test articles: case, spread, first chars

SYSTEMS = [('human', 'Human order'), ('box', 'Box order'), ('kit', 'Kit student'), ('codex', 'Codex alone'),
           ('solo', 'Claude Code alone'), ('hint', 'Claude Code + 4 hints'), ('ours', 'Ours (human + AI)'),
           ('claude', 'Claude (teacher)')]


def jl(p):
    return {r['fold']: r['text'] for r in map(json.loads, open(p, encoding='utf-8'))}


def main(solo, hint, codex):
    P, pages = RP.load()
    folds = sorted({p['fold'] for p in pages})
    texts = {'kit': jl(os.path.join(KITD, 'baselines/best_open_test.jsonl')), 'claude': jl(os.path.join(KITD, 'baselines/claude_groups_test.jsonl')),
             'solo': jl(solo), 'hint': jl(hint), 'codex': jl(codex),
             'ours': {f: RP.spread_text(pages, P, f) for f in folds},
             'box': {f: RP.spread_text(pages, {'edges': [[] for _ in pages], 't': 2.0}, f) for f in folds}}
    scores = {f: {s: round(C2.score(f, texts[s][f], 'block')['order_in_read'], 3) for s in texts} for f in folds}
    for f in folds:
        scores[f]['human'] = 1.0
    arts = []
    for f in folds:
        pis = [i for i, p in enumerate(pages) if p['fold'] == f]
        where = {}; occ = defaultdict(list)                     # input line text -> its (page, line) copies in order
        for pi in pis:
            for i, l in enumerate(pages[pi]['lines']):
                occ[l].append((pi, i))
        order = {}                                              # system -> {page: [line ids in reading order]}
        for s, T in texts.items():
            used = defaultdict(int); per = defaultdict(list)
            for l in T[f].split('\n'):
                pi, i = occ[l][used[l]]; used[l] += 1; per[pi].append(i)
            order[s] = per
        for pn, pi in enumerate(pis, 1):
            pg = pages[pi]; L = pg['lines']; Pg = G.Page(L, pg['boxes'])
            keys = H.align_keys(f, Pg.L); byb = defaultdict(list)
            for i, k in enumerate(keys):
                if k is not None:
                    byb[k[0]].append(i)
            for b, ls in byb.items():
                if len(ls) < MIN_LINES:
                    continue
                ls.sort(key=lambda i: keys[i][1]); mine = set(ls)
                rank = {i: r for r, i in enumerate(ls)}
                letter = {}
                for i in ls:
                    letter.setdefault(pg['boxes'][i], 'abcdefghijklmnop'[len(letter)])
                reads = {}
                seqs = dict((s, order[s][pi]) for s in texts); seqs['human'] = None
                for s, seq in seqs.items():
                    if seq is None:                                # human order: the block itself, in label order
                        seq = ls
                    pos = {i: j for j, i in enumerate(seq)}
                    pieces = 1 + sum(1 for a, c in zip(ls, ls[1:]) if pos[c] != pos[a] + 1)
                    lo, hi = min(pos[i] for i in ls), max(pos[i] for i in ls)
                    segs = []                        # ['T', box letter, [ranks in the block]] | ['O', n lines, first line]
                    for i in seq[lo:hi + 1]:
                        if i in mine:
                            lab = letter[pg['boxes'][i]]
                            if segs and segs[-1][0] == 'T' and segs[-1][1] == lab:
                                segs[-1][2].append(rank[i])
                            else:
                                segs.append(['T', lab, [rank[i]]])
                        elif segs and segs[-1][0] == 'O':
                            segs[-1][1] += 1
                        else:
                            segs.append(['O', 1, L[i][:24]])
                    reads[s] = {'pieces': pieces, 'segs': segs}
                boxes = [{'letter': v, 'box': [int(x) for x in k.split(',')]} for k, v in letter.items()]
                arts.append({'id': len(arts), 'fold': f, 'page': pn, 'n': len(ls), 'first': L[ls[0]][:20],
                             'lines': [L[i] for i in ls], 'boxes': boxes, 'reads': reads})
    featured = []
    for n, f, start in FEATURED:
        hit = [a for a in arts if a['fold'] == f and start in ''.join(a['lines'])[:60]]
        if hit:
            featured.append({'case': n, 'id': max(hit, key=lambda a: a['n'])['id']})
    data = {'systems': SYSTEMS, 'folds': folds, 'scores': scores, 'articles': arts, 'featured': featured,
            'means': {s: round(sum(scores[f][s] for f in folds) / len(folds), 3) for s, _ in SYSTEMS}}
    out = os.path.join(HERE, 'viewer', 'data.js')
    open(out, 'w', encoding='utf-8').write('window.VIEWER = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n')
    print('articles', len(arts), 'featured', featured, 'means', data['means'], '->', out, os.path.getsize(out) // 1024, 'KB')


if __name__ == '__main__':
    main(*sys.argv[1:4])
