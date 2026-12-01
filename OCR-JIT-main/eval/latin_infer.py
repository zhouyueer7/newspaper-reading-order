"""Track B: read the Clm 3501 test bands with CHURRO-3B (optionally + a LoRA adapter) on one GPU, via vLLM.

    python eval/latin_infer.py --adapter runs/e2e_v1 --out preds/e2e_v1_test.jsonl
    python eval/latin_infer.py --out preds/zeroshot_test.jsonl          # untaught model (loops; CER ~4.7)
"""
import argparse, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from agent import e2e  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('--adapter'); ap.add_argument('--out', required=True)
ap.add_argument('--base', default='stanford-oval/churro-3B'); ap.add_argument('--data', default='data/latin/test.jsonl')
a = ap.parse_args()
os.chdir(ROOT)
e2e.TEST_FILE = a.data
e2e.infer(a.adapter, a.out, a.base)
