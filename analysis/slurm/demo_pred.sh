#!/bin/bash
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -o /juice2/scr2/nlp/cs224v/yueerz/logs/%x-%j.out
Y=/juice2/scr2/nlp/cs224v/yueerz; R=$Y/runs; C=$Y/code
cd /nlp/scr2/zikai/yueerz/224V-OCR-JIT/OCR-JIT-main
export SCRATCH=$Y/scratch; { source env.sh >/dev/null 2>&1 || true; }
export PYTHONPATH=$C:/nlp/scr2/zikai/yueerz/224V-OCR-JIT/analysis PYTHONDONTWRITEBYTECODE=1 LABELS=claude_own KIT=$PWD
mkdir -p $R/demo
FINE=1 QMATCH=1 BACK=$R/geo_mcb_testVimg:q9b PRED=$R/demo/pred_best.json DUMP=$R/demo/check.json \
  .venv/bin/python $C/test_score.py runs/geo_mc_vl runs/geo_out_x q9vlrlT $R/geo_testVimgvl 2>&1 | grep -E "chosen|TEST|QMATCH"
ls -la $R/demo
