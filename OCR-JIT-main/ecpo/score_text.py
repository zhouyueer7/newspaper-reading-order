"""Score {fold, text} jsonl files: character F1 + decomposed block contiguity (prints one line per file)."""
import json, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'dsl'))
import contiguity2 as C2, eval_ecpo as EV  # noqa: E402
for p in sys.argv[1:]:
    rows = [(j['fold'], j['text']) for j in map(json.loads, open(p))]
    print(os.path.basename(p), 'F1 %.3f' % st.mean(EV.score_one(f, x)['f1'] for f, x in rows), C2.summary(rows, 'block'), flush=True)
