#!/bin/bash
# Backward MC (geo_mcb.py), run from the mentor space while /nlp/scr2/zikai is full.  bash mcb_jobs.sh {prep|gpu CV|score}
Y=/juice2/scr2/nlp/cs224v/yueerz; D=$Y/runs/geo_mcb_vl; C=$Y/code
cd /nlp/scr2/zikai/yueerz/224V-OCR-JIT/OCR-JIT-main && { source env.sh >/dev/null 2>&1 || true; }
export PYTHONPATH=/nlp/scr2/zikai/yueerz/224V-OCR-JIT/analysis PYTHONDONTWRITEBYTECODE=1 LABELS=claude_own KIT=$PWD
export VL_IMAGES=$Y/images VLLM_USE_FLASHINFER_SAMPLER=0 NOTHINK=1 MAXSEQS=64 MAXLEN=8192
set -e
case $1 in
prep) .venv/bin/python $C/geo_mcb.py build runs/geo_out_x $D; .venv/bin/python $C/geo_mcb.py test runs/geo_test $D ;;
gpu) CV=$2; O=$((1-CV)); M=Qwen/Qwen3.5-9B; A=$Y/runs/mcb_q9b_cv$CV
  .venv/bin/python $C/vl_sft.py --base $M --data $D/traindev_cv$O.jsonl --out $A --images $VL_IMAGES --epochs 3
  .venv/bin/python $C/geo_mc.py infer $D --cv $CV --model $M --adapter $A --tag q9b
  .venv/bin/python $C/geo_mc.py infer $D --cv 2 --model $M --adapter $A --tag q9b_t$CV ;;
score) export BACK=$D:q9b
  echo "== dev, forward q9vlrl + backward q9b"; .venv/bin/python $C/geo_edge2.py runs/geo_mc_vl runs/geo_out_x q9vlrl _co 2>&1 | grep cross-tuned
  echo "== test"; .venv/bin/python $C/test_score.py runs/geo_mc_vl runs/geo_out_x q9vlrl runs/geo_test_vl 2>&1 | grep -E "chosen|TEST" ;;
esac
case $1 in
reward) REF=claude NP=32 .venv/bin/python $C/geo_rl_reward.py $D runs/geo_out_x ;;
rl) CV=$2; O=$((1-CV)); M=Qwen/Qwen3.5-9B; A=$Y/runs/mcb_q9brl_cv$CV
  .venv/bin/python $C/vl_rl_train.py --base $M --init $Y/runs/mcb_q9b_cv$CV --items $D/items_cv$O.jsonl \
      --reward $D/reward_refclaude_cv$O.json --out $A --images $VL_IMAGES
  .venv/bin/python $C/geo_mc.py infer $D --cv $CV --model $M --adapter $A --tag q9brl
  .venv/bin/python $C/geo_mc.py infer $D --cv 2 --model $M --adapter $A --tag q9brl_t$CV ;;
mix) export BACK=$D:q9b MIX=q9vl
  echo "== dev, forward q9vlrl+q9vl, backward q9b"; .venv/bin/python $C/geo_edge2.py runs/geo_mc_vl runs/geo_out_x q9vlrl _co 2>&1 | grep cross-tuned
  echo "== test"; .venv/bin/python $C/test_score.py runs/geo_mc_vl runs/geo_out_x q9vlrl runs/geo_test_vl 2>&1 | grep -E "chosen|TEST" ;;
score2) export BACK=$D:${BT:-q9brl}
  echo "== dev, forward q9vlrl, backward $BACK"; .venv/bin/python $C/geo_edge2.py runs/geo_mc_vl runs/geo_out_x q9vlrl _co 2>&1 | grep cross-tuned
  echo "== test"; .venv/bin/python $C/test_score.py runs/geo_mc_vl runs/geo_out_x q9vlrl runs/geo_test_vl 2>&1 | grep -E "chosen|TEST" ;;
esac
case $1 in
dumps) O=$Y/runs/test_dumps; mkdir -p $O
  DUMP=$O/rl.json .venv/bin/python $C/test_score.py runs/geo_mc_vl runs/geo_out_x q9vlrl runs/geo_test_vl 2>&1 | grep TEST
  DUMP=$O/rl_b.json BACK=$D:q9b .venv/bin/python $C/test_score.py runs/geo_mc_vl runs/geo_out_x q9vlrl runs/geo_test_vl 2>&1 | grep TEST
  DUMP=$O/rl_brl.json BACK=$D:q9brl .venv/bin/python $C/test_score.py runs/geo_mc_vl runs/geo_out_x q9vlrl runs/geo_test_vl 2>&1 | grep TEST
  DUMP=$O/mix_b.json BACK=$D:q9b MIX=q9vl .venv/bin/python $C/test_score.py runs/geo_mc_vl runs/geo_out_x q9vlrl runs/geo_test_vl 2>&1 | grep TEST
  .venv/bin/python $C/test_boot.py rl=$O/rl.json rl+b=$O/rl_b.json rl+brl=$O/rl_brl.json mix+b=$O/mix_b.json ;;
esac
