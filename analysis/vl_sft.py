"""LoRA SFT of a multimodal model (Qwen3.5) on image MC items (analysis/vl_items.py: system, user, target, img).
Loss only on the target letter. LoRA on the language model's attention + MLP projections (vision tower frozen); the
saved keys are model.language_model.* , which vLLM loads directly (no fix_lora_keys needed).
    python ../analysis/vl_sft.py --base Qwen/Qwen3.5-9B --data runs/geo_mc_vl/traindev_cv1.jsonl --out runs/mc_q9vl_cv0 \
        --images /juice2/scr2/nlp/cs224v/yueerz/images
"""
import argparse, json, math, os, random, sys
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vl_items as VL   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--images', required=True); ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--rank', type=int, default=16); ap.add_argument('--accum', type=int, default=8); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed)
proc = AutoProcessor.from_pretrained(a.base)
model = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                         target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'))
model.print_trainable_parameters()
data = [json.loads(l) for l in open(a.data)]
eos = proc.tokenizer.eos_token


def enc(r):
    msgs = [{"role": "system", "content": [{"type": "text", "text": r['system']}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r['user']}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    img = VL.render(r['img'], a.images)
    full = proc(text=[prompt + r['target'] + eos], images=[img], return_tensors='pt')
    n_prompt = proc(text=[prompt], images=[img], return_tensors='pt')['input_ids'].shape[1]
    labels = full['input_ids'].clone(); labels[:, :n_prompt] = -100
    return {k: v.cuda() for k, v in full.items()}, labels.cuda()


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
steps = math.ceil(a.epochs * len(data) / a.accum)
sch = get_cosine_schedule_with_warmup(opt, max(1, steps // 20), steps)
model.train()
for ep in range(a.epochs):
    random.shuffle(data); run = 0.0
    for i, r in enumerate(data):
        inp, lab = enc(r)
        if os.environ.get('VL_KEEP') == '1':        # same loss, logits only for the target positions (long prompts OOM)
            m = int((lab != -100).sum()); lg = model(**inp, logits_to_keep=m + 1).logits[:, :-1].float()
            loss = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab[:, -m:].reshape(-1)) / a.accum
        else:
            loss = model(**inp, labels=lab).loss / a.accum
        loss.backward(); run += loss.item() * a.accum
        if (i + 1) % a.accum == 0 or i == len(data) - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
    print(f'epoch {ep + 1} loss {run / len(data):.4f}', flush=True)
model.save_pretrained(a.out)
print('saved', a.out, flush=True)
