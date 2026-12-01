"""Compile the agent: LoRA-fine-tune a Qwen VL student on teacher trajectories (multi-turn, multi-image, tools as tags).

    python agent/train_agent.py --base stanford-oval/churro-3B --data data/agent_sft.jsonl \
        --leaves p_00058,...  --out runs/agent_K8

Loss only on assistant turns (every pass, every tool call, every decision). Images: the unit image and every
zoom crop, in order. Conversations longer than --max-len tokens are skipped (and counted).
"""
import argparse, json, math, os, random, sys, time

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True)
ap.add_argument('--data', required=True)
ap.add_argument('--leaves', help='comma-separated leaves to train on (default: all)')
ap.add_argument('--units', help='JSON list of [leaf, unit] (the JIT stream)')
ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--task', choices=['read', 'adjudicate'], help='train a specialist on one conversation type only')
ap.add_argument('--upweight-tools', type=int, default=1,
                help='repeat conversations that contain a bank call this many times (rare actions are under-learned)')
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--rank', type=int, default=32)
ap.add_argument('--accum', type=int, default=4)
ap.add_argument('--max-len', type=int, default=14000)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
random.seed(a.seed)
torch.manual_seed(a.seed)

convs = [json.loads(l) for l in open(a.data)]
if a.leaves:
    convs = [c for c in convs if c['leaf'] in set(a.leaves.split(','))]
if a.units:
    keep = {tuple(x) for x in json.load(open(a.units))}
    convs = [c for c in convs if (c['leaf'], c['unit']) in keep]
if a.task:
    convs = [c for c in convs if c.get('task') == a.task]
if a.upweight_tools > 1:
    banky = [c for c in convs if any('<tool_call>' in p.get('text', '') and '"lookup_' in p.get('text', '')
                                     for m in c['messages'] if m['role'] == 'assistant' for p in m['content'])]
    convs += banky * (a.upweight_tools - 1)
    print(f'{len(banky)} conversations with bank calls, upweighted x{a.upweight_tools}', flush=True)
print(f'{len(convs)} conversations', flush=True)

proc = AutoProcessor.from_pretrained(a.base, min_pixels=C.MIN_PIXELS, max_pixels=C.MAX_PIXELS)
tok = proc.tokenizer
START = tok.encode('<|im_start|>assistant\n', add_special_tokens=False)
END = tok.convert_tokens_to_ids('<|im_end|>')
model = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
    target_modules=r'.*model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
                   r'|.*model\.layers.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'))
model.print_trainable_parameters()


def encode(conv):
    msgs, images = [], []
    for m in conv['messages']:
        content = []
        for c in m['content']:
            if c['type'] == 'image':
                content.append({"type": "image"})
                images.append(Image.open(c['path']).convert('RGB'))
            else:
                content.append({"type": "text", "text": c['text']})
        msgs.append({"role": m['role'], "content": content})
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    enc = proc(text=[text], images=images or None, return_tensors='pt')
    ids = enc['input_ids'][0].tolist()
    if len(ids) > a.max_len:
        return None
    labels = [-100] * len(ids)
    i = 0
    while i < len(ids):
        if ids[i:i + len(START)] == START:   # an assistant turn: learn everything up to and including <|im_end|>
            j = i + len(START)
            while j < len(ids) and ids[j] != END:
                labels[j] = ids[j]
                j += 1
            if j < len(ids):
                labels[j] = ids[j]
            i = j
        i += 1
    enc['labels'] = torch.tensor([labels])
    return {k: v.cuda() for k, v in enc.items()}


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
steps = math.ceil(a.epochs * len(convs) / a.accum)
sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 20), steps)
model.train()
t0, skipped = time.time(), set()
for ep in range(a.epochs):
    order = convs[:]
    random.shuffle(order)
    run, n = 0.0, 0
    for i, c in enumerate(order):
        batch = encode(c)
        if batch is None:
            skipped.add((c['leaf'], c['unit']))
            continue
        loss = model(**batch).loss / a.accum
        loss.backward()
        run += loss.item() * a.accum
        n += 1
        if n % a.accum == 0 or i == len(order) - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    print(f'epoch {ep + 1}/{a.epochs} loss {run / max(1, n):.4f} trained {n} skipped(long) {len(skipped)} '
          f'{time.time() - t0:.0f}s', flush=True)

os.makedirs(a.out, exist_ok=True)
model.save_pretrained(a.out)
json.dump({**vars(a), "conversations": len(convs), "skipped_long": sorted(skipped),
           "seconds": round(time.time() - t0)}, open(os.path.join(a.out, 'train_meta.json'), 'w'), indent=1)
print('saved', a.out)
