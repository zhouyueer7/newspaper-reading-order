#!/bin/bash
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -o /juice2/scr2/nlp/cs224v/yueerz/logs/%x-%j.out
# Threshold transfer (CPU): finer grid (FINE=1) and edge-rate matching dev -> test (QMATCH=1, label-free), on the best
# system and near-equal variants. TESTALL=1 prints test at every t (diagnostic only).
Y=/juice2/scr2/nlp/cs224v/yueerz; R=$Y/runs; C=$Y/code
cd /nlp/scr2/zikai/yueerz/224V-OCR-JIT/OCR-JIT-main
export SCRATCH=$Y/scratch; { source env.sh >/dev/null 2>&1 || true; }
export PYTHONPATH=/nlp/scr2/zikai/yueerz/224V-OCR-JIT/analysis PYTHONDONTWRITEBYTECODE=1 LABELS=claude_own KIT=$PWD TESTALL=1
PY=.venv/bin/python; FD=runs/geo_mc_vl; TV=$R/geo_testVimgvl; B=$R/geo_mcb_testVimg; O=$R/test_dumps
ts() { $PY $C/test_score.py $1 runs/geo_out_x $2 $3 2>&1 | grep -E "chosen|TEST|every|QMATCH"; }
run() { n=$1; shift
  echo "=== $n: best";          DUMP=$O/Q${n}_best.json BACK=$B:q9b  ts $FD q9vlrlT $TV
  echo "=== $n: + backward TTA"; DUMP=$O/Q${n}_f2b.json  BACK=$B:q9bT ts $FD q9vlrlT $TV
  echo "=== $n: second 8";       DUMP=$O/Q${n}_k16.json  BACK=$B:q9b  ts $R/k16_dev q9vlrlK $R/k16_test
  echo "=== $n: image cuts, no TTA"; DUMP=$O/Q${n}_img.json BACK=$B:q9b ts $FD q9vlrl $TV; }
FINE=1 run fine
FINE=1 QMATCH=1 run fq
FINE=1 QMATCH=1 BAG=10 run fqb
$PY $C/test_boot.py best=$O/T_tta.json fine=$O/Qfine_best.json fq=$O/Qfq_best.json fqb=$O/Qfqb_best.json \
    fq_f2b=$O/Qfq_f2b.json fq_k16=$O/Qfq_k16.json fq_img=$O/Qfq_img.json fqb_k16=$O/Qfqb_k16.json 2>&1 | grep -E "fold-mean| - best"
date
