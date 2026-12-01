"""Score band readings against CATMuS human ground truth.

    python catmus/score.py data/catmus/test.jsonl preds/catmus/opus_test.jsonl [more...]   (pred files: {id, pred})

CER: NFC, whitespace runs collapsed, line breaks kept, declared gaps [...n...] removed (scored as missing).
Skeleton CER: common.skel_text (abbreviation marks dropped, u/v and i/j folded) - insensitive to transcription
convention, so it separates reading errors from convention differences. Letter CER: & -> et, skeleton letters with all spacing removed - pure reading accuracy. By script family: letter CER.
"""
import collections, json, os, re, sys, unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import common as C  # noqa: E402


def norm(t):
    t = unicodedata.normalize('NFC', re.sub(r'\[\.\.\.[^\]]*\]', '', t or ''))
    return '\n'.join(' '.join(l.split()) for l in t.split('\n') if l.strip())


def letters(t):
    """Reading accuracy free of convention and spacing: & -> et, skeleton letters only, no spaces or breaks."""
    t = re.sub(r'\[\.\.\.[^\]]*\]', ' ', (t or '').replace('&', 'et').replace('⁊', 'et'))
    return ''.join(C.skel(w) for w in t.split())


def main():
    gt = {j['id']: j for j in map(json.loads, open(sys.argv[1]))}
    for f in sys.argv[2:]:
        P = {j['id']: j.get('pred', '') for j in map(json.loads, open(f))}
        keys = [k for k in gt if k in P]
        agg = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])
        for k in keys:
            g, p = gt[k]['target'], P[k]
            a, b = norm(g), norm(p)
            sa, sb = C.skel_text(g), C.skel_text(p)
            for grp in ('all', gt[k]['script']):
                x = agg[grp]
                x[0] += C.editdistance.eval(b, a); x[1] += max(1, len(a))
                x[2] += C.editdistance.eval(sb, sa); x[3] += max(1, len(sa))
                la, lb = letters(g), letters(p)
                x[4] += C.editdistance.eval(lb, la); x[5] += max(1, len(la))
        al = agg.pop('all')
        print(f"{os.path.basename(f):34s} bands {len(keys):4d}  CER {al[0] / al[1]:.3f}  skelCER {al[2] / al[3]:.3f}  letterCER {al[4] / al[5]:.3f}   " +
              '  '.join(f'{s[:6]} {v[4] / v[5]:.2f}' for s, v in sorted(agg.items())))


if __name__ == '__main__':
    main()
