"""Sanity checks for block contiguity: corrupt the HUMAN transcription in controlled ways and score it.
Perfect order + OCR-like noise should score near 1; interleaved columns should score low."""
import json, os, random, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'dsl'))
import eval_ecpo as EV, churroir as G  # noqa: E402

folds = [f for s, f in json.load(open(os.path.join(HERE, '..', 'data/ecpo_churro/complete_folds.json'))) if s == 'test']
R = random.Random(0)
POOL = '的一是不了人我在有他這中大來上國個到說們為子和你地出道也時年得就那要下以生會自著去之過家學對可她裡後小麼心多天而能好都然沒日於起還發成事只作當想看文無開手十用主行方又如前所本見經頭面公同三已老從動兩長知民樣現分將外但身些與高意進把法此實回二理美點月明其種聲全工己話兒者向情部正名定女問力機給等幾很業最間新什打便位因重被走電四第門相次東政海口使教西再平真聽世氣信北少關并內加化由卻代軍產入先山五太水萬市眼體別處總才場師書比住員九笑性通目華報'


def noisy(s, sub=0.0, dele=0.0):
    out = []
    for ch in s:
        r = R.random()
        if r < dele:
            continue
        out.append(R.choice(POOL) if r < dele + sub else ch)
    return ''.join(out)


def interleave(blocks, w=6):
    """Read pairs of stacked blocks column by column (w chars per column) - the reader's failure."""
    out = []
    for a, b in zip(blocks[0::2], blocks[1::2] + ['']):
        for i in range(0, max(len(a), len(b)), w):
            out.append(a[i:i + w]); out.append(b[i:i + w])
    return ''.join(out)


cases = {'exact': lambda bl: ''.join(bl), 'blocks shuffled': lambda bl: ''.join(R.sample(bl, len(bl))),
         '5% misreads': lambda bl: ''.join(noisy(b, .05) for b in bl), '10% misreads': lambda bl: ''.join(noisy(b, .10) for b in bl),
         '20% misreads': lambda bl: ''.join(noisy(b, .20) for b in bl), '10% dropped': lambda bl: ''.join(noisy(b, 0, .10) for b in bl),
         '10% misread + 10% dropped': lambda bl: ''.join(noisy(b, .10, .10) for b in bl),
         'stacked pairs interleaved': interleave}
for name, fn in cases.items():
    sc = []
    for f in folds:
        gt = G.parse(open(os.path.join(EV.GT_DIR, f + '.cir'), encoding='utf-8').read())
        bl = [EV.han(''.join(l.text for b in z.blocks for l in b.lines)) for s in gt.pages for z in s.zones]
        bl = [b for b in bl if len(b) >= 2]
        sc.append(EV.score_one(f, fn(bl)).get('contiguity') or 0)
    print(f'{name:28s} contiguity {st.mean(sc):.3f}', flush=True)
