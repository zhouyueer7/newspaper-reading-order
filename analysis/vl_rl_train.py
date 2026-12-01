"""RL step 2 (GPU): fine-tune the multiple-choice successor model to maximise the EXPECTED page-score reward of its
answer, instead of imitating a label. Every item has one answer token (A.., Z), so the policy gradient of GRPO can be
computed exactly: loss = - sum_a p(a) * r(a) * SCALE, with p = softmax over the option letters only and r from
geo_rl_reward.py (change in block order when only that decision is applied). Starts from the SFT adapter (q14dev).
A KL term to the starting distribution (computed once before training) keeps it from drifting.
IMAGE version (vl_rl_train.py): same loss, items from analysis/vl_items.py (prompt = page crop + text), model loaded
with AutoModelForImageTextToText; the init adapter is a vl_sft.py adapter (keys already in language_model).
    python ../analysis/vl_rl_train.py --base Qwen/Qwen3.5-9B --init runs/mc_q9vl_cv0 --images $VL_IMAGES \
        --items runs/geo_mc_vl/items_cv1.jsonl --reward runs/geo_mc_vl/reward_refclaude_cv1.json --out runs/mc_q9vlrl_cv0
"""
import argparse, json, math, random, sys, os
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vl_items as VL   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--init', required=True)
ap.add_argument('--items', required=True); ap.add_argument('--reward', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--lr', type=float, default=2e-5)
ap.add_argument('--accum', type=int, default=8); ap.add_argument('--scale', type=float, default=200.0)
ap.add_argument('--beta', type=float, default=0.05); ap.add_argument('--max-len', type=int, default=3072)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--images', required=True)
a = ap.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed)
SYSTEM = "You are an expert in historical Chinese newspapers and OCR."
try:
    import geo_pairs as G
    SYSTEM = G.SYSTEM
except Exception:
    pass
LET = 'ABCDEFGH'
proc = AutoProcessor.from_pretrained(a.base); tok = proc.tokenizer
model = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
model = PeftModel.from_pretrained(model, a.init, is_trainable=True)
tid = {c: tok.encode(c, add_special_tokens=False)[0] for c in LET + 'Z'}

items = [json.loads(l) for l in open(a.items)]
rew = dict((i, r) for i, r in json.load(open(a.reward)))
data = []
for idx, it in enumerate(items):
    r = rew.get(idx)
    if r is None or max(abs(x) for x in r) < 1e-4:          # no decision on this item changes the score: no gradient
        continue
    data.append((it, r))
print(f'items {len(items)}, with a non-zero reward {len(data)}', flush=True)


def enc(it):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": it['user']}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return {k: v.cuda() for k, v in proc(text=[prompt], images=[VL.render(it['img'], a.images)], return_tensors='pt').items()}


def opt_logp(inp, n):
    logits = model(**inp).logits[0, -1].float()
    sel = torch.stack([logits[tid[c]] for c in LET[:n] + 'Z'])
    return torch.log_softmax(sel, -1)


model.eval(); ref = []
with torch.no_grad():                                        # starting distribution, for the KL term and a printout
    for it, r in data:
        ref.append(opt_logp(enc(it), len(it['cands'])).exp().cpu())
er0 = sum(float((p * torch.tensor(r)).sum()) for p, (_, r) in zip(ref, data)) / len(data)
print(f'start: mean expected reward {er0:.6f}', flush=True)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
steps = math.ceil(a.epochs * len(data) / a.accum)
sch = get_cosine_schedule_with_warmup(opt, max(1, steps // 20), steps)
model.train(); order = list(range(len(data)))
for ep in range(a.epochs):
    random.shuffle(order); run_r = run_kl = 0.0
    for n_, j in enumerate(order):
        it, r = data[j]
        lp = opt_logp(enc(it), len(it['cands'])); p = lp.exp()
        rt = torch.tensor(r, device=p.device)
        er = (p * rt).sum()
        kl = (p * (lp - torch.log(ref[j].to(p.device).clamp_min(1e-8)))).sum()
        loss = (-er * a.scale + a.beta * kl) / a.accum
        loss.backward(); run_r += float(er); run_kl += float(kl)
        if (n_ + 1) % a.accum == 0 or n_ == len(order) - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
        if (n_ + 1) % 500 == 0:
            print(f'  ep {ep + 1} step {n_ + 1}: mean expected reward {run_r / (n_ + 1):.6f} kl {run_kl / (n_ + 1):.4f}', flush=True)
    print(f'epoch {ep + 1}: mean expected reward {run_r / len(order):.6f} (start {er0:.6f}) kl {run_kl / len(order):.4f}', flush=True)
model.save_pretrained(a.out)
print('saved', a.out)
