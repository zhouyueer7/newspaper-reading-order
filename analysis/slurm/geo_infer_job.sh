#!/bin/bash
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:00:00
#SBATCH -o logs/%x-%j.out
# P1 inference only (no training): re-cut and re-score with an existing adapter, e.g. at another join threshold.
#   INPUT=claude BTHR=0.99 OUT=runs/geo_out_x99 sbatch -J inf99_cv0 -p jag-hi,jag-standard --account=nlp --qos=normal \
#       --constraint=48G --gres=gpu:1 ../analysis/slurm/geo_infer_job.sh 0 runs/geo_P1x_cv0 P1x
set -euo pipefail
source ${STARTER:-$HOME/cs224v-starter}/env.sh
export VLLM_USE_FLASHINFER_SAMPLER=0
CV=$1; AD=$2; TAG=$3; M=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
python ../analysis/geo_infer.py --variant P1 --cv $CV --model $M --adapter $AD --out ${OUT} --tag ${TAG}_cv${CV} --bthr ${BTHR:-0.8}
date
