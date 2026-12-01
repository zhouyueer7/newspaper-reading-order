#!/bin/bash
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 10:00:00
#SBATCH -o logs/%x-%j.out
# Image cutting model: LoRA SFT (vl_sft.py) on half 1-CV's balanced pairs, P(join) for every in-box pair of half CV.
#   sbatch -J vc_cv0 $GPU ../analysis/slurm/vlcut_job.sh 0 q9cut
set -e
source env.sh
export VLLM_USE_FLASHINFER_SAMPLER=0 NOTHINK=1
CV=$1; TAG=$2; OTHER=$((1-CV)); D=${VCDIR:-runs/vl_cut}; M=${VLM:-Qwen/Qwen3.5-9B}
export VL_IMAGES=${VL_IMAGES:-/juice2/scr2/nlp/cs224v/yueerz/images}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
.venv/bin/python ../analysis/vl_sft.py --base $M --data $D/train_cv${OTHER}.jsonl --out runs/vc_${TAG}_cv${CV} \
    --images $VL_IMAGES --epochs ${EP:-1} --seed ${SEED:-0}
date
.venv/bin/python ../analysis/vl_cut.py infer $D --cv $CV --model $M --adapter runs/vc_${TAG}_cv${CV} --tag ${TAG}
date
