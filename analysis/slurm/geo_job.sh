#!/bin/bash
#SBATCH -p gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:00:00
#SBATCH -o logs/%x-%j.out
# Pairwise stitcher, one variant x one CV half: LoRA-train Qwen2.5-7B on the other half, P(yes) on this half.
#   cd OCR-JIT-main && sbatch -J geo_P3_cv0 ../analysis/slurm/geo_job.sh P3 0          (SMOKE=1 for a 5-min check)
set -euo pipefail
source ${STARTER:-$HOME/cs224v-starter}/env.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export VLLM_USE_FLASHINFER_SAMPLER=0   # flashinfer JIT-compiles its sampler and needs nvcc, which FarmShare GPU nodes lack
V=$1; CV=$2; M=${MODEL:-Qwen/Qwen2.5-7B-Instruct}; TAG=${TAG:-$V}   # TAG/DATADIR/EP/SEED: round-2 variants or reruns, e.g. TAG=P1hn DATADIR=runs/geo_pairs_hn EP=1
DATA=${DATADIR:-runs/geo_pairs}/train_${V}_cv${CV}.jsonl; AD=runs/geo_${TAG}_cv${CV}; OUT=${OUTDIR:-runs/geo_out}
EP=${EP:-2}; LIM=0
if [ "${SMOKE:-0}" = 1 ]; then head -64 $DATA > $TMPDIR/smoke.jsonl; DATA=$TMPDIR/smoke.jsonl; AD=$TMPDIR/ad; OUT=runs/geo_smoke; EP=1; LIM=1; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date; python apps/text_sft.py --base $M --data $DATA --out $AD --epochs $EP --rank 16 --max-len 2048 --seed ${SEED:-0}
date; python ../analysis/geo_infer.py --variant $V --cv $CV --model $M --adapter $AD --out $OUT --tag ${TAG}_cv${CV} --limit-pages $LIM
date
