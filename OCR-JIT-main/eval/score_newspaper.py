"""Track A scorer (ECPO newspapers): character F1 + reading-order metrics against the human transcription.

    python eval/score_newspaper.py data/newspaper/baselines/*.jsonl [yours.jsonl ...]

Prediction file: one {"fold", "text"} per line for the 23 test folds (or 22 dev folds). "text" is the page's full
text in your reading order, one line per printed line. Records that carry only "zones" are joined zone by zone.
Reports (higher is better):
  F1             characters recovered (bag of characters)
  coverage       share of human blocks found in the text
  order_in_read  block order: within each article, do the pieces come in the right order (the headline metric)
  whole_in_read  share of articles read in one unbroken run
  contiguity2    coverage x ordering, the combined score
Scoring aligns every page and takes ~1-2 minutes per file on a laptop.
"""
import json, os, statistics as st, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'ecpo')); sys.path.insert(0, os.path.join(ROOT, 'dsl')); sys.path.insert(0, ROOT)
import contiguity2 as C2, eval_ecpo as EV  # noqa: E402


def rows_of(path):
    out = []
    for j in map(json.loads, open(path, encoding='utf-8')):
        text = j.get('text') or '\n'.join(z['text'] for z in j.get('zones', []))
        out.append((j['fold'], text))
    return out


if __name__ == '__main__':
    for p in sys.argv[1:]:
        rows = rows_of(p)
        f1 = st.mean(EV.score_one(f, x)['f1'] for f, x in rows)
        print(os.path.basename(p), 'F1 %.3f' % f1, C2.summary(rows, 'block'), flush=True)
