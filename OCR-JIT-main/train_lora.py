"""Compile step: LoRA-fine-tune a Qwen2.5-VL-family student on teacher transcriptions.

    python train_lora.py --base stanford-oval/churro-3B --train p_00058,p_00059 --out runs/churro_K2

Loss is on the assistant tokens only. Training length is set by examples
seen, not epochs, so that K=1 and K=8 get comparable compute per example
(capped at MAX_EPOCHS passes over a tiny set).
"""
import argparse, json, math, os, random, time

import torch
from PIL import Image, ImageEnhance
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, AutoModelForImageTextToText, get_cosine_schedule_with_warmup

import common as C

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True)
ap.add_argument('--train', help='comma-separated leaves')
ap.add_argument('--train-set', help='JSON list of [leaf, region] pairs (the JIT stream)')
ap.add_argument('--out', required=True)
ap.add_argument('--labels', help='teacher predictions (jsonl) that replace the H targets')
ap.add_argument('--pairs', help='jsonl of {"image", "target"} pairs (e.g. newspaper zone crops); replaces --train')
ap.add_argument('--system', help='a file holding the instruction (default: the manuscript prompt in common.py)')
ap.add_argument('--user', default=None, help='the user turn text (default: common.USER)')
ap.add_argument('--no-augment', action='store_true', help='no image augmentation (geometry-sensitive targets, e.g. layouts)')
ap.add_argument('--drop-kraken', action='store_true', help='drop regions whose target is mostly kraken text')
ap.add_argument('--examples', type=int, default=1500, help='examples seen in total')
ap.add_argument('--max-epochs', type=int, default=15)
ap.add_argument('--min-epochs', type=int, default=3)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--rank', type=int, default=32)
ap.add_argument('--accum', type=int, default=4)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()

random.seed(a.seed)
torch.manual_seed(a.seed)
if a.pairs:
    recs = [dict(json.loads(l), leaf='pairs', region=str(i)) for i, l in enumerate(open(a.pairs))]
elif a.train_set:
    keep = {tuple(x) for x in json.load(open(a.train_set))}
    recs = [r for r in C.load() if (r['leaf'], r['region']) in keep]
else:
    recs = C.load(set(a.train.split(',')))
if a.labels:
    L = {(j['leaf'], j['region']): j['pred'] for f in a.labels.split(',') for j in map(json.loads, open(f))
         if 'error' not in j}
    recs = [dict(r, target=L[(r['leaf'], r['region'])]) for r in recs if (r['leaf'], r['region']) in L]
if not a.labels:  # H has no empty units; a teacher's empty answer is a lesson in blank-region honesty
    recs = [r for r in recs if r['target'].strip()]
if a.drop_kraken:
    recs = [r for r in recs if r['frac_kraken'] <= 0.5]
epochs = min(a.max_epochs, max(a.min_epochs, math.ceil(a.examples / max(1, len(recs)))))
print(f'{len(recs)} regions, {epochs} epochs', flush=True)

SYSTEM = open(a.system).read().strip() if a.system else C.SYSTEM
proc = AutoProcessor.from_pretrained(a.base, min_pixels=C.MIN_PIXELS, max_pixels=C.MAX_PIXELS)
model = AutoModelForImageTextToText.from_pretrained(
    a.base, dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
    target_modules=r'.*model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
                   r'|.*model\.layers.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'))
model.print_trainable_parameters()


def augment(img):
    # small photometric and scale jitter: microfilm tone varies across a leaf
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.15))
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.9, 1.1))
    s = random.uniform(0.9, 1.1)
    return img.resize((max(28, round(img.width * s)), max(28, round(img.height * s))), Image.BICUBIC)


def encode(r):
    img = augment(Image.open(r['image']).convert('RGB'))
    msgs = [{"role": "system", "content": [{"type": "text", "text": r.get('system', SYSTEM)}]},   # per-example prompts allowed
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r.get('user', a.user or C.USER)}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
    full = prompt + r['target'] + '<|im_end|>\n'
    enc = proc(text=[full], images=[img], return_tensors='pt')
    n_prompt = proc(text=[prompt], images=[img], return_tensors='pt')['input_ids'].shape[1]
    labels = enc['input_ids'].clone()
    labels[:, :n_prompt] = -100
    enc['labels'] = labels
    return {k: v.cuda() for k, v in enc.items()}


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
steps = math.ceil(epochs * len(recs) / a.accum)
sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 20), steps)
model.train()
t0, step, seen = time.time(), 0, 0
for ep in range(epochs):
    order = recs[:]
    random.shuffle(order)
    run = 0.0
    for i, r in enumerate(order):
        loss = model(**encode(r)).loss / a.accum
        loss.backward()
        run += loss.item() * a.accum
        seen += 1
        if seen % a.accum == 0 or i == len(order) - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
    print(f'epoch {ep + 1}/{epochs} loss {run / len(order):.4f} {time.time() - t0:.0f}s', flush=True)

os.makedirs(a.out, exist_ok=True)
model.save_pretrained(a.out)
json.dump({**vars(a), "regions": len(recs), "epochs": epochs, "steps": step,
           "seconds": round(time.time() - t0)}, open(os.path.join(a.out, 'train_meta.json'), 'w'), indent=1)
print('saved', a.out)
