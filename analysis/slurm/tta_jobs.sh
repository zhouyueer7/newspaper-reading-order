#!/bin/bash
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -o /juice2/scr2/nlp/cs224v/yueerz/logs/%x-%j.out
# Test-time augmentation of the forward image MC (analysis/geo_tta.py): options reversed, averaged with the original.
# Dev (out-of-fold adapters, so edge2 is fitted on TTA'd dev too) + test on the current best (all-dev image cuts).
#   bash tta_jobs.sh {make | dev CV | test J | score}
Y=/juice2/scr2/nlp/cs224v/yueerz; R=$Y/runs; C=$Y/code; M=Qwen/Qwen3.5-9B
cd /nlp/scr2/zikai/yueerz/224V-OCR-JIT/OCR-JIT-main
export SCRATCH=$Y/scratch; { source env.sh >/dev/null 2>&1 || true; }
export PYTHONPATH=/nlp/scr2/zikai/yueerz/224V-OCR-JIT/analysis PYTHONDONTWRITEBYTECODE=1 LABELS=claude_own KIT=$PWD
export VL_IMAGES=$Y/images VLLM_USE_FLASHINFER_SAMPLER=0 NOTHINK=1 MAXSEQS=64 MAXLEN=8192
PY=.venv/bin/python; FD=runs/geo_mc_vl; TV=$R/geo_testVimgvl; B=$R/geo_mcb_testVimg; DD=$R/tta_dev; DT=$R/tta_test
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true; date
case $1 in
make) for c in 0 1; do $PY $C/geo_tta.py make $FD $DD $c | tail -3; done; $PY $C/geo_tta.py make $TV $DT 2 | tail -3 ;;
dev) $PY $C/geo_mc.py infer $DD --cv $2 --model $M --adapter runs/mc_q9vlrl_cv$2 --tag q9vlrl ;;
test) $PY $C/geo_mc.py infer $DT --cv 2 --model $M --adapter runs/mc_q9vlrl_cv$2 --tag q9vlrl_t$2 ;;
score) O=$R/test_dumps
  for c in 0 1; do $PY $C/geo_tta.py merge $FD $DD $c q9vlrl q9vlrlT; done
  for j in 0 1; do $PY $C/geo_tta.py merge $TV $DT 2 q9vlrl_t$j q9vlrlT_t$j; done
  echo "== dev deviation top-1 (orig / reversed / TTA mean)"
  $PY - <<'EOF'
import json, os
os.chdir('runs/geo_mc_vl'); L = 'ABCDEFGH'
for c in (0, 1):
    it = [json.loads(l) for l in open(f'items_cv{c}.jsonl')]
    rev = dict(json.load(open(f'/juice2/scr2/nlp/cs224v/yueerz/runs/tta_dev/mc_q9vlrl_cv{c}.json'))['res'])
    rr = [json.loads(l) for l in open(f'/juice2/scr2/nlp/cs224v/yueerz/runs/tta_dev/items_cv{c}.jsonl')]
    out = []
    for name, f in (('orig', None), ('tta', 'q9vlrlT')):
        r = dict(json.load(open(f'mc_{f or "q9vlrl"}_cv{c}.json'))['res']); h = n = 0
        for i, ps in r.items():
            g = it[i]['gold']
            if g in (None, 'Z') or it[i]['cands'][L.index(g)] == it[i]['k'] + 1:
                continue
            n += 1; h += max(range(len(ps)), key=ps.__getitem__) == L.index(g)
        out.append(f'{name} {h / n:.3f}')
    h = n = 0
    for i, ps in rev.items():
        g = rr[i]['gold']; o = it[i]
        if g in (None, 'Z') or o['cands'][L.index(o['gold'])] == o['k'] + 1:
            continue
        n += 1; h += max(range(len(ps)), key=ps.__getitem__) == L.index(g)
    print(f'cv{c}: ' + ' | '.join(out) + f' | reversed alone {h / n:.3f} (n {n})')
EOF
  echo "== best (all-dev image cuts) with TTA forward MC"
  DUMP=$O/T_tta.json BACK=$B:q9b $PY $C/test_score.py $FD runs/geo_out_x q9vlrlT $TV 2>&1 | grep -E "chosen|TEST"
  $PY $C/test_boot.py best=$O/V_img.json tta=$O/T_tta.json 2>&1 | grep -E "fold-mean| - best" ;;
esac
date
