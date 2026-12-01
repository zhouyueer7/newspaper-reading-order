#!/bin/bash
#SBATCH -p sphinx
#SBATCH --gres=gpu:1
#SBATCH --constraint=80G|141G
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 6:00:00
#SBATCH -J b_e2e
#SBATCH -o logs/%x-%j.out
# Track B reference run: LoRA-teach CHURRO-3B (band image -> Claude's final text), read the 69 test bands, score.
# usage: sbatch slurm/track_b_e2e_student.sh e2e_v1      (expect skel CER ~0.26; ~15 min training on one GPU)
set -euo pipefail
source ${STARTER:-$HOME/cs224v-starter}/env.sh
python train_lora.py --base stanford-oval/churro-3B --pairs data/latin/train.jsonl --examples 860 \
  --max-epochs 4 --min-epochs 4 --out runs/$1
python eval/latin_infer.py --adapter runs/$1 --out preds/$1_test.jsonl
python eval/score_latin.py preds/$1_test.jsonl
