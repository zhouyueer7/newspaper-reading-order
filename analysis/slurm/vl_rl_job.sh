#!/bin/bash
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# Image MC RL (analysis/vl_rl_train.py) from an image SFT adapter, trained on half 1-CV, inference on half CV.
#   sbatch -J vlrl_cv0 $GPU ../analysis/slurm/vl_rl_job.sh 0 q9vl q9vlrl     (extra trainer args in RLARGS)
set -e
source env.sh
export VLLM_USE_FLASHINFER_SAMPLER=0 NOTHINK=1 MAXSEQS=${MAXSEQS:-64} MAXLEN=${MAXLEN:-8192}
CV=$1; INIT=$2; TAG=$3; OTHER=$((1-CV)); D=${MCDIR:-runs/geo_mc_vl}; M=${VLM:-Qwen/Qwen3.5-9B}
export VL_IMAGES=${VL_IMAGES:-/juice2/scr2/nlp/cs224v/yueerz/images}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
.venv/bin/python ../analysis/vl_rl_train.py --base $M --init runs/mc_${INIT}_cv${CV} --items $D/items_cv${OTHER}.jsonl \
    --reward $D/${RW:-reward_refclaude}_cv${OTHER}.json --out runs/mc_${TAG}_cv${CV} --images $VL_IMAGES ${RLARGS}
date
.venv/bin/python ../analysis/geo_mc.py infer $D --cv $CV --model $M --adapter runs/mc_${TAG}_cv${CV} --tag ${TAG}
date
