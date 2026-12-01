"""CHURRO-3B reads CATMuS bands: zero-shot (its native XML prompt) or with a compiled LoRA (catmus/prompt.txt).

    python catmus/student.py data/catmus/test.jsonl preds/catmus/churro_zs.jsonl
    python catmus/student.py data/catmus/test.jsonl preds/catmus/churro_opus.jsonl --adapter runs/catmus_opus
"""
import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bands')
    ap.add_argument('out')
    ap.add_argument('--adapter')
    ap.add_argument('--base', default='stanford-oval/churro-3B')
    a = ap.parse_args()
    import tempfile, torch
    from PIL import Image
    from vllm import LLM, SamplingParams
    model_dir = a.base
    if a.adapter:
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        model_dir = tempfile.mkdtemp(dir=os.environ.get('TMPDIR', '/tmp'))
        m = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16)
        PeftModel.from_pretrained(m, a.adapter).merge_and_unload().save_pretrained(model_dir)
        AutoProcessor.from_pretrained(a.base).save_pretrained(model_dir)
        del m
    recs = [json.loads(l) for l in open(a.bands)]
    llm = LLM(model=model_dir, max_model_len=16384, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs={"min_pixels": C.MIN_PIXELS, "max_pixels": C.MAX_PIXELS},
              gpu_memory_utilization=0.85, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=2048, repetition_penalty=1.05)
    if a.adapter:
        system, user = open(os.path.join(HERE, 'prompt.txt')).read().strip(), [{"type": "text", "text": "Transcribe this band."}]
    else:
        system, user = C.CHURRO_SYSTEM, []
    msgs = [[{"role": "system", "content": system},
             {"role": "user", "content": [{"type": "image_pil", "image_pil": Image.open(r['image']).convert('RGB')}] + user}]
            for r in recs]
    with open(a.out, 'w') as fo:
        for r, o in zip(recs, llm.chat(msgs, sp)):
            t = o.outputs[0].text
            pred = '\n'.join(C.churro_lines(t)) if not a.adapter else t.strip()
            fo.write(json.dumps({"id": r['id'], "pred": pred, "finish": o.outputs[0].finish_reason}, ensure_ascii=False) + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
