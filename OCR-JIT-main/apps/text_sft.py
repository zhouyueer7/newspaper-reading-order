"""LoRA-teach a small text model on (system, user, target) triples; loss only on the target.

    python apps/text_sft.py --base Qwen/Qwen2.5-Coder-7B-Instruct --data pairs.jsonl --out runs/x --epochs 3
"""
import argparse, json, math, os, random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--rank', type=int, default=16); ap.add_argument('--accum', type=int, default=8)
ap.add_argument('--max-len', type=int, default=8192); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed)
tok = AutoTokenizer.from_pretrained(a.base)
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                         target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
data = [json.loads(l) for l in open(a.data)]


def enc(r):
    msgs = [{"role": "system", "content": r['system']}, {"role": "user", "content": r['user']}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **({'enable_thinking': False} if os.environ.get('NOTHINK') == '1' else {}))
    p = tok(prompt, add_special_tokens=False)['input_ids']
    t = tok(r['target'] + tok.eos_token, add_special_tokens=False)['input_ids']
    ids = (p + t)[-a.max_len:]
    labels = ([-100] * len(p) + t)[-a.max_len:]
    return torch.tensor([ids]).cuda(), torch.tensor([labels]).cuda()


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
steps = math.ceil(a.epochs * len(data) / a.accum)
sch = get_cosine_schedule_with_warmup(opt, max(1, steps // 20), steps)
model.train()
for ep in range(a.epochs):
    random.shuffle(data); run = 0.0
    for i, r in enumerate(data):
        ids, lab = enc(r)
        loss = model(input_ids=ids, labels=lab).loss / a.accum
        loss.backward(); run += loss.item() * a.accum
        if (i + 1) % a.accum == 0 or i == len(data) - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
    print(f'epoch {ep + 1} loss {run / len(data):.4f}', flush=True)
model.save_pretrained(a.out)
print('saved', a.out)
