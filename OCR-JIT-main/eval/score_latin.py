"""Track B scorer (Clm 3501): skeleton CER of a prediction file against the teacher's final text, overall and per role.

    python eval/score_latin.py data/latin/baseline_e2e_test.jsonl [more.jsonl ...]

Prediction file: one {"leaf", "unit", "pred"} per line, for the bands of data/latin/test.jsonl. A missing band
counts as an empty prediction. Lower is better; the reference is Claude's adjudicated reading, not human ground truth.
"""
import json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
import common as C  # noqa: E402

TEST = os.path.join(ROOT, 'data', 'latin', 'test.jsonl')


def score(path):
    ref = {(j['leaf'], j['unit']): j for j in map(json.loads, open(TEST, encoding='utf-8'))}
    pred = {(j['leaf'], j['unit']): j['pred'] for j in map(json.loads, open(path, encoding='utf-8'))}
    e = n = 0
    by = {}
    for k, r in ref.items():
        a, b = C.skel_text(r['target']), C.skel_text(pred.get(k, ''))
        d = C.cer(b, a) * max(1, len(a))
        e += d; n += max(1, len(a))
        x = by.setdefault(r['role'], [0, 0]); x[0] += d; x[1] += max(1, len(a))
    return e / n, {role: v[0] / v[1] for role, v in sorted(by.items())}, sum(k in pred for k in ref), len(ref)


if __name__ == '__main__':
    for p in sys.argv[1:]:
        cer, by, got, total = score(p)
        print(f'{os.path.basename(p):32s} bands {got}/{total}  skel CER {cer:.3f}  ' +
              '  '.join(f'{r} {v:.2f}' for r, v in by.items()))
