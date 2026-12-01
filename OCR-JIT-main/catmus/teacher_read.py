"""Opus reads CATMuS bands (single pass, same prompt as the students). Resumable; stops starting bands at --budget.

    LITELLM_KEY=... JIT_REPO=... python catmus/teacher_read.py data/catmus/test.jsonl preds/catmus/opus_test.jsonl --budget 15
"""
import argparse, json, os, re, sys, threading
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from agent import teacher as T  # noqa: E402

SYSTEM = open(os.path.join(HERE, 'prompt.txt')).read().strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bands')
    ap.add_argument('out')
    ap.add_argument('--budget', type=float, required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--model', default=T.MODEL)
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.bands)]
    if a.limit:
        recs = recs[:a.limit]
    done = {json.loads(l)['id']: json.loads(l)['usd'] for l in open(a.out)} if os.path.exists(a.out) else {}
    spent = [sum(done.values())]
    lock = threading.Lock()
    fo = open(a.out, 'a')

    def one(r):
        with lock:
            if spent[0] >= a.budget:
                return
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "image", "path": r['image']},
                                             {"type": "text", "text": "Transcribe this band."}]}]
        d = T.call(msgs, None, a.model)
        usd = T.cost(d.get('usage'), a.model)
        ch = d['choices'][0]
        text = (ch['message'].get('content') or '').strip()
        text = text.strip('`').strip()
        text = re.split(r'\n\s*\n', text)[0].strip()   # a note after a blank line is not transcription
        with lock:
            spent[0] += usd
            fo.write(json.dumps({"id": r['id'], "pred": text, "finish": ch.get('finish_reason'), "usd": round(usd, 5),
                                 "model": a.model}, ensure_ascii=False) + '\n')
            fo.flush()

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, [r for r in recs if r['id'] not in done]))
    print(f'spent ${spent[0]:.2f}')


if __name__ == '__main__':
    main()
