#!/bin/bash
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -o /juice2/scr2/nlp/cs224v/yueerz/logs/%x-%j.out
# ALL-DEV image cutting model (vl_cut.py) in the fixed setting. Test cuts at the same number of joins as the all-dev
# text cutter (label-free), V = img (image P alone), ens (mean of all-dev and dev-half image cutters) or mix (mean of image and all-dev text P). Everything after the cut
# is the best system unchanged: ranker fitted on the dev text-cut runs, forward q9vlrl + backward q9b (dev-half means), edge2.
#   bash vcA_jobs.sh {train | prep V | inf V F|B | score}
Y=/juice2/scr2/nlp/cs224v/yueerz; R=$Y/runs; C=$Y/code; M=Qwen/Qwen3.5-9B
cd /nlp/scr2/zikai/yueerz/224V-OCR-JIT/OCR-JIT-main
export SCRATCH=$Y/scratch; { source env.sh >/dev/null 2>&1 || true; }
export PYTHONPATH=/nlp/scr2/zikai/yueerz/224V-OCR-JIT/analysis PYTHONDONTWRITEBYTECODE=1 LABELS=claude_own KIT=$PWD
export VL_IMAGES=$Y/images VLLM_USE_FLASHINFER_SAMPLER=0 NOTHINK=1 MAXSEQS=64 MAXLEN=8192
A=/nlp/scr2/zikai/yueerz/224V-OCR-JIT/analysis; PY=.venv/bin/python; VC=$R/vl_cut; VT=$R/vl_cut_test; TN=$R/geo_testA; BD=$R/geo_mcb_vl
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true; date
case $1 in
train2)                                        # all-dev cutter, 2 epochs (dev halves: 2 epochs cut wrong joins 195->171, 150->145)
  $PY $C/vl_sft.py --base $M --data $VC/train_all.jsonl --out $R/vc_q9cutA2 --images $VL_IMAGES --epochs 2; date
  $PY $C/vl_cut.py infer $VT --cv 2 --model $M --adapter $R/vc_q9cutA2 --tag q9cutA2_t0
  ln -sfn $VT/vc_q9cutA2_t0_cv2.json $VT/vc_q9cutA2_t1_cv2.json ;;
train)
  $PY -c "import random,sys; L=[l for f in sys.argv[2:] for l in open(f)]; random.Random(0).shuffle(L); open(sys.argv[1],'w').writelines(L); print(len(L))" \
      $VC/train_all.jsonl $VC/train_cv0.jsonl $VC/train_cv1.jsonl
  $PY $C/vl_sft.py --base $M --data $VC/train_all.jsonl --out $R/vc_q9cutA --images $VL_IMAGES --epochs 1; date
  $PY $C/vl_cut.py infer $VT --cv 2 --model $M --adapter $R/vc_q9cutA --tag q9cutA_t0
  ln -sfn $VT/vc_q9cutA_t0_cv2.json $VT/vc_q9cutA_t1_cv2.json ;;
prep) V=$2; T=$R/geo_testV$V; TV=$R/geo_testV${V}vl; B=$R/geo_mcb_testV$V; DV=$R/geo_out_xVC; mkdir -p $T $TV $B $DV
  for c in 0 1; do ln -sfn $PWD/runs/geo_out_x/open_P1x_cv$c.json $DV/open_VC_cv$c.json; done   # dev = text-cut runs
  [ $V = mix ] && export MIXTEXT=1; CT=q9cutA; [ $V = ens ] && CT=q9cutA,q9cut; [ $V = tta ] && CT=q9cutA,q9cutAw; [ $V = e2 ] && CT=q9cutA2   # ens: all-dev + dev-half cutters
  TH=$($PY $C/vl_cut_testruns.py $TN $VT $CT $T); echo "join threshold on test ($V): $TH"
  BTHR=$TH ACTX=6 BCTX=4 XBOX=1 $PY $A/test_prep.py $DV $T VC 2>&1 | tail -3
  $PY $C/vl_items.py test $T $TV
  for f in rank_cv2_co.json open_P1_cv2.json; do ln -sfn $T/$f $TV/$f; done
  $PY $C/geo_mcb.py test $T $B
  for c in 0 1; do ln -sfn $BD/items_cv$c.jsonl $B/items_cv$c.jsonl; ln -sfn $BD/mc_q9b_cv$c.json $B/mc_q9b_cv$c.json; done ;;
inf) V=$2; TV=$R/geo_testV${V}vl; B=$R/geo_mcb_testV$V
  for j in 0 1; do
    if [ "$3" = F ]; then $PY $C/geo_mc.py infer $TV --cv 2 --model $M --adapter runs/mc_q9vlrl_cv$j --tag q9vlrl_t$j
    else $PY $C/geo_mc.py infer $B --cv 2 --model $M --adapter $R/mcb_q9b_cv$j --tag q9b_t$j; fi; date
  done ;;
score) O=$R/test_dumps; X=""
  for V in img mix ens; do
    [ -f $R/geo_testV${V}vl/mc_q9vlrl_t1_cv2.json ] && [ -f $R/geo_mcb_testV$V/mc_q9b_t1_cv2.json ] || continue
    echo "== all-dev image cuts ($V) + best MC"
    DUMP=$O/V_$V.json BACK=$R/geo_mcb_testV$V:q9b $PY $C/test_score.py runs/geo_mc_vl runs/geo_out_x q9vlrl $R/geo_testV${V}vl 2>&1 | grep -E "chosen|TEST"
    X="$X $V=$O/V_$V.json"
  done
  $PY $C/test_boot.py best=$O/A_Chalf.json $X 2>&1 | grep -E "fold-mean| - best" ;;
esac
date
