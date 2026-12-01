"""CATMuS Medieval (Latin) -> 6-line bands with human ground truth, for profiling / compiling / evaluating.

    python catmus/build_bands.py --raw ../catmus/raw --out data/catmus

CATMuS ships single line images in reading order per hand. Consecutive MainZone default lines of one file are
stacked (native scale, left-aligned, white ground, small gap) into a band image like the Clm 3501 bands; the band's
ground truth is the lines' human transcriptions (graphematic, abbreviations unresolved, NFD in the source -> NFC).
Test: up to --test-per-hand bands from each test-split file (hands never seen in training). Train: up to
--train-per-hand bands per train-split file.
"""
import argparse, glob, io, json, os, unicodedata


def bands_of(rows, size, k):
    run, runs = [], []
    for r in rows:
        if r['region'] == 'MainZone' and r['line_type'] == 'DefaultLine' and r['text'].strip():
            run.append(r)
            if len(run) == size:
                runs.append(run); run = []
        else:
            run = []
    if k == 0:
        return []
    if len(runs) <= k:
        return runs
    step = len(runs) / k
    return [runs[int(i * step)] for i in range(k)]


def stack(lines, gap=6):
    from PIL import Image
    ims = [Image.open(io.BytesIO(r['im']['bytes'])).convert('RGB') for r in lines]
    W, H = max(i.width for i in ims), sum(i.height for i in ims) + gap * (len(ims) - 1)
    out = Image.new('RGB', (W, H), 'white')
    y = 0
    for i in ims:
        out.paste(i, (0, y)); y += i.height + gap
    s = min(1.0, 1400 / W)          # keep bands near the Clm band scale
    return out.resize((int(W * s), int(H * s))) if s < 1 else out


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lines', type=int, default=6)
    ap.add_argument('--test-per-hand', type=int, default=8)
    ap.add_argument('--train-per-hand', type=int, default=15)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'img'), exist_ok=True)
    n = {}
    for split in ('test', 'train'):
        with open(os.path.join(a.out, f'{split}.jsonl'), 'w') as fo:
            for f in sorted(glob.glob(os.path.join(a.raw, f'{split}_*.parquet'))):
                rows = pq.read_table(f).to_pylist()
                hand = os.path.basename(f).split('.Part-')[0].split('_', 1)[1]
                k = a.test_per_hand if split == 'test' else a.train_per_hand
                for j, b in enumerate(bands_of(rows, a.lines, k)):
                    bid = f"{split}-{n.get(split, 0):04d}"
                    n[split] = n.get(split, 0) + 1
                    img = os.path.join(a.out, 'img', bid + '.png')
                    stack(b).save(img)
                    fo.write(json.dumps({
                        "id": bid, "split": split, "hand": hand, "century": b[0]['century'],
                        "script": b[0]['script_type'], "genre": b[0]['genre'], "shelfmark": b[0]['shelfmark'],
                        "image": img, "lines": len(b),
                        "target": '\n'.join(unicodedata.normalize('NFC', r['text']) for r in b)},
                        ensure_ascii=False) + '\n')
    print(n)


if __name__ == '__main__':
    main()
