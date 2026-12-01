"""Test-time augmentation for the forward image MC (2026-11-14): ask again with the 8 options in another order
(text blocks and the letters drawn on the image relabelled), map the probabilities back to the original letters and
average with the original answer (several orderings: merge with DST='d1,d2'). PERM = new position -> old position (default: reversed).
    make:  python ../analysis/geo_tta.py make SRC DST CV            -> DST/items_cv{CV}.jsonl (+ 'perm')
    aug:   python ../analysis/geo_tta.py aug TRAIN.jsonl OUT.jsonl _       -> SFT rows + permuted copies
    merge: python ../analysis/geo_tta.py merge SRC DST CV TAG OUT   -> SRC/mc_{OUT}_cv{CV}.json = mean(orig, permuted mapped back)
"""
import json, os, random, re, sys
LET = 'ABCDEFGH'
PERM = [int(x) for x in os.environ.get('PERM', '7,6,5,4,3,2,1,0').split(',')]


def permute(it):
    n = len(it['cands']); perm = [p for p in PERM if p < n]        # new j -> old perm[j]
    head, rest = it['user'].split('\n\nA (', 1); rest = 'A (' + rest
    blocks = re.split(r'\n(?=[A-H] \()', rest)
    tail = ''
    if len(blocks) != n:
        raise ValueError(f'{len(blocks)} blocks for {n} candidates')
    last = blocks[-1]; m = re.search(r'\n\n|\nZ: ', last)          # text after the last option (backward MC: Z line)
    if m:
        blocks[-1], tail = last[:m.start()], last[m.start():]
    new = [LET[j] + blocks[perm[j]][1:] for j in range(n)]
    v = dict(it, cands=[it['cands'][p] for p in perm], perm=perm, user=head + '\n\n' + '\n'.join(new) + tail)
    if it.get('gold') not in (None, 'Z'):
        v['gold'] = LET[perm.index(LET.index(it['gold']))]
    if it.get('img', {}).get('cands'):                             # forward MC: letters drawn on the image
        cs = it['img']['cands']; v['img'] = dict(it['img'], cands=[[LET[j]] + cs[perm[j]][1:] for j in range(n)])
    return v


if __name__ == '__main__':
    mode, src, dst = sys.argv[1:4]; cv = sys.argv[4] if len(sys.argv) > 4 else None
    if mode == 'aug':                                                 # SFT rows: original + permuted copy (target remapped)
        rows = [json.loads(l) for l in open(src)]; out = []
        for r in rows:
            n = len(r['img']['cands']); v = permute(dict(r, cands=list(range(n)), gold=r['target']))
            out += [r, {k: v[k] for k in r if k != 'target'} | {'target': v['gold']}]
        random.Random(0).shuffle(out)
        with open(dst, 'w') as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(f'aug: {len(rows)} -> {len(out)} rows'); sys.exit()
    if mode == 'make':
        os.makedirs(dst, exist_ok=True)
        items = [json.loads(l) for l in open(os.path.join(src, f'items_cv{cv}.jsonl'))]
        with open(os.path.join(dst, f'items_cv{cv}.jsonl'), 'w') as f:
            for it in items:
                f.write(json.dumps(permute(it), ensure_ascii=False) + '\n')
        print('--- permuted example ---\n' + permute(items[0])['user'][-1500:])
    else:
        tag, out = sys.argv[5:7]                                      # DST may be 'd1,d2,...' (several orderings)
        a = json.load(open(os.path.join(src, f'mc_{tag}_cv{cv}.json'))); views = []
        for d in dst.split(','):
            views.append(([json.loads(l) for l in open(os.path.join(d, f'items_cv{cv}.jsonl'))],
                          dict(json.load(open(os.path.join(d, f'mc_{tag}_cv{cv}.json')))['res'])))
        res = []
        for idx, ps in a['res']:
            acc = [list(ps)]
            for items, b in views:
                if idx in b:
                    q = b[idx]; perm = items[idx]['perm']; back = [0.0] * len(ps)
                    for j, p in enumerate(perm):
                        back[p] = q[j]
                    back[-1] = q[-1]                                   # Z stays Z
                    acc.append(back)
            res.append([idx, [round(sum(x) / len(acc), 4) for x in zip(*acc)]])
        json.dump(dict(a, res=res), open(os.path.join(src, f'mc_{out}_cv{cv}.json'), 'w'))
        print(f'merged {len(res)} -> mc_{out}_cv{cv}.json')
