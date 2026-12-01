"""Run a compiled student as the agent: the same two-turn protocol, real tools, vLLM, all units in lock-step.

    python agent/student_run.py --base stanford-oval/churro-3B --adapter runs/agent_K8 \
        --leaves p_00066,p_00067,p_00068,p_00069 --out preds/agent_K8

Writes <out>/<leaf>/<unit>.json shaped like a teacher trace (messages, parsed passes, tool calls), so the two are
scored the same way.
"""
import argparse, json, os, re, shutil, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import common as C  # noqa: E402
from agent import protocol as P  # noqa: E402
from agent.sft import TOOL_PROMPT  # noqa: E402

CALL = re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.S)
MAX_ROUNDS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--adapter')
    ap.add_argument('--leaves', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seat', default=os.path.join(C.HERE, 'preds', 'churro_native_all.jsonl'))
    ap.add_argument('--stage', choices=['both', 'read', 'adjudicate'], default='both',
                    help='two-model agent: run only the read conversation, or only the adjudication (from --from)')
    ap.add_argument('--from', dest='from_dir', help='with --stage adjudicate: the read-stage output directory')
    a = ap.parse_args()

    import torch
    from PIL import Image
    model_dir, tmp = a.base, None
    if a.adapter:
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR', '/tmp'))
        m = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16)
        PeftModel.from_pretrained(m, a.adapter).merge_and_unload().save_pretrained(tmp)
        AutoProcessor.from_pretrained(a.base).save_pretrained(tmp)
        del m
        model_dir = tmp
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_dir, max_model_len=24000, limit_mm_per_prompt={"image": 12},
              mm_processor_kwargs={"min_pixels": C.MIN_PIXELS, "max_pixels": C.MAX_PIXELS},
              gpu_memory_utilization=0.85, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=4096, repetition_penalty=1.05, stop=['</tool_call>'],
                        include_stop_str_in_output=True)
    seat = {(j['leaf'], j['region']): j['pred'] for j in map(json.loads, open(a.seat))}
    system = P.SYSTEM + TOOL_PROMPT.replace('{names}', "lookup_abbreviation, lookup_titulus, lookup_term_of_art, zoom_line")

    # one state per unit
    S = []
    for rec in C.load(set(a.leaves.split(','))):
        if rec.get('new_page'):
            continue
        img = Image.open(rec['image']).convert('RGB')
        for u in P.units(rec, img, P.checklist(rec)):
            lines = (seat.get((rec['leaf'], rec['region'])) or '').split('\n')
            if u['unit'] != rec['region'] and lines:
                k = len(lines) / max(1, u['of'])
                lines = lines[max(0, int((u['first_line'] - 1) * k) - 1):
                              int((u['first_line'] - 1 + len(u['ck']['lines'])) * k) + 1]
            seat_text = '\n'.join(f'  {l}' for l in lines if l.strip()) or '  (no reading)'
            where = f"Region {rec['region']} of leaf {rec['leaf']} (role recorded: {rec['role']})" \
                if u['unit'] == rec['region'] else \
                f"Lines {u['first_line']}-{u['first_line'] + len(u['ck']['lines']) - 1} of the {u['of']}-line region " \
                f"{rec['region']} of leaf {rec['leaf']} (role recorded: {rec['role']}), numbered here from 1"
            head = where + ".\n" + P.checklist_text(u['unit'], u['ck'], u['img'].size)
            first = head + "\n\n" + P.PASSES['read'].replace('{second_seat}', seat_text)
            S.append({"rec": rec, "u": u, "pass": 0, "rounds": 0, "done": False, "parsed": {}, "header": head,
                      "msgs": [{"role": "system", "content": system},
                               {"role": "user", "content": [{"type": "image_pil", "image_pil": u['img']},
                                                            {"type": "text", "text": first}]}],
                      "log": []})
    if a.stage == 'adjudicate':
        # continue from another model's read stage: the adjudication is a fresh conversation anyway
        for st in S:
            p = os.path.join(a.from_dir, st['rec']['leaf'], f"{st['u']['unit']}.json")
            prev = json.load(open(p)) if os.path.exists(p) else None
            read = (prev or {}).get('parsed', {}).get('read')
            if not read or '_parse_error' in read:
                st['done'] = True
                st['parsed'] = (prev or {}).get('parsed', {'read': {'_parse_error': 'no read stage'}})
                st['log'] = (prev or {}).get('log', [])
                continue
            st['parsed'] = {'read': read}
            st['log'] = prev.get('log', [])
            st['pass'] = 1
            st['msgs'] = [st['msgs'][0], {"role": "user", "content": [
                {"type": "image_pil", "image_pil": st['u']['img']},
                {"type": "text", "text": st['header'] + "\n\n" + P.worklist(read) + "\n\n" + P.PASSES['adjudicate']}]}]
    print(f'{len(S)} units', flush=True)

    while True:
        live = [s for s in S if not s['done']]
        if not live:
            break
        outs = llm.chat([s['msgs'] for s in live], sp, use_tqdm=False)
        for s, o in zip(live, outs):
            text = o.outputs[0].text
            s['msgs'].append({"role": "assistant", "content": text})
            s['log'].append({"pass": P.ORDER_COMPACT[s['pass']], "assistant": text})
            calls = CALL.findall(text)
            s['rounds'] += 1
            if calls and s['rounds'] < MAX_ROUNDS:
                parts, imgs = [], []
                for c in calls:
                    try:
                        j = json.loads(c)
                        res, im = P.run_tool(j.get('name', ''), j.get('arguments') or {}, s['u']['img'], s['u']['ck'])
                    except Exception as e:  # noqa: BLE001 - a malformed call is the student's error, reported back
                        res, im = f'tool error: {e}', None
                    s['log'].append({"tool": c, "result": res[:500]})
                    parts.append({"type": "text", "text": '<tool_response>' + res + '</tool_response>'})
                    if im is not None:
                        imgs.append({"type": "image_pil", "image_pil": im})
                s['msgs'].append({"role": "user", "content": parts + imgs})
                continue
            name = P.ORDER_COMPACT[s['pass']]
            try:
                s['parsed'][name] = P.parse_json(text)
            except Exception as e:  # noqa: BLE001
                s['parsed'][name] = {"_parse_error": str(e)}
            s['pass'] += 1
            s['rounds'] = 0
            if s['pass'] >= len(P.ORDER_COMPACT) or '_parse_error' in s['parsed'][name] or a.stage == 'read':
                s['done'] = True
            else:   # adjudication is its own conversation: image, checklist, the student's own work items
                s['msgs'] = [s['msgs'][0], {"role": "user", "content": [
                    {"type": "image_pil", "image_pil": s['u']['img']},
                    {"type": "text", "text": s['header'] + "\n\n" + P.worklist(s['parsed']['read']) + "\n\n"
                                             + P.PASSES['adjudicate']}]}]

    for s in S:
        d = os.path.join(a.out, s['rec']['leaf'])
        os.makedirs(d, exist_ok=True)
        json.dump({"leaf": s['rec']['leaf'], "region": s['rec']['region'], "unit": s['u']['unit'],
                   "role": s['rec']['role'], "parsed": s['parsed'], "log": s['log']},
                  open(os.path.join(d, f"{s['u']['unit']}.json"), 'w'), ensure_ascii=False, indent=1)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
