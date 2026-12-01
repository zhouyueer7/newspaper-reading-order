"""Teaching pairs for an open stitcher from the reference's assembly step (Claude groupings of dev pages,
ecpo/stitch_claude.py). Augmentation: the boxes of a page are shuffled (lines inside a box keep their order) and ids
renumbered, so the model learns to group by content and position, not by input order. Test is never used.
    python ecpo/make_stitch_pairs.py preds/ecpo/eng/stC_dev.jsonl data/stitch_pairs.jsonl --aug 5
"""
import argparse, json, random, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stitch import PROMPT, SYSTEM  # noqa: E402


def groups_of(raw, n):
    m = re.search(r'\{.*\}', raw, re.S)
    try:
        g = json.loads(m.group(0))['groups']
    except Exception:   # noqa: BLE001
        return None
    seen, out = set(), []
    for grp in g:
        gg = [i for i in grp if isinstance(i, int) and 0 <= i < n and i not in seen]
        seen.update(gg)
        if gg:
            out.append(gg)
    rest = [i for i in range(n) if i not in seen]
    return out + ([rest] if rest else [])


ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--aug', type=int, default=5)
a = ap.parse_args(); R = random.Random(0); n = 0
with open(a.out, 'w') as fo:
    for j in map(json.loads, open(a.inp)):
        for sid, p in j['pages'].items():
            L, B = p['lines'], p['boxes']; g = groups_of(p['raw'], len(L))
            if not g:
                continue
            boxes = []
            for i, b in enumerate(B):
                if not boxes or boxes[-1][0] != b:
                    boxes.append((b, []))
                boxes[-1][1].append(i)
            for v in range(a.aug + 1):
                bs = boxes[:] if v == 0 else R.sample(boxes, len(boxes))
                old = [i for _, ids in bs for i in ids]; new = {o: k for k, o in enumerate(old)}
                body = '\n'.join(f'{new[o]} | {B[o]} | {L[o]}' for o in old)
                tgt = json.dumps({"groups": [[new[i] for i in grp] for grp in g]})
                fo.write(json.dumps({"system": SYSTEM, "user": PROMPT.format(lines=body), "target": tgt}, ensure_ascii=False) + '\n'); n += 1
print('pairs', n)
