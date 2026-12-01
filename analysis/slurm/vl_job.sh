#!/bin/bash
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Image MC (analysis/vl_items.py): LoRA SFT of a multimodal model on half 1-CV, inference on half CV.
#   sbatch -J vl_cv0 $GPU ../analysis/slurm/vl_job.sh 0 q9vl
set -e
source env.sh
export VLLM_USE_FLASHINFER_SAMPLER=0 NOTHINK=1 MAXSEQS=${MAXSEQS:-64} MAXLEN=${MAXLEN:-8192}
CV=$1; TAG=$2; OTHER=$((1-CV)); D=${MCDIR:-runs/geo_mc_vl}; M=${VLM:-Qwen/Qwen3.5-9B}
export VL_IMAGES=${VL_IMAGES:-/juice2/scr2/nlp/cs224v/yueerz/images}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
[ "${SKIPTRAIN:-0}" = 1 ] || .venv/bin/python ../analysis/vl_sft.py --base $M --data $D/${TRAIN:-traindev}_cv${OTHER}.jsonl \
    --out runs/mc_${TAG}_cv${CV} --images $VL_IMAGES --epochs ${EP:-3} --seed ${SEED:-0}
date
.venv/bin/python ../analysis/geo_mc.py infer $D --cv $CV --model $M --adapter runs/mc_${TAG}_cv${CV} --tag ${TAG}
date
