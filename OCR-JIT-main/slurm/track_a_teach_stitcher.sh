#!/bin/bash
#SBATCH -p sphinx
#SBATCH --gres=gpu:1
#SBATCH --constraint=141G
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 16:00:00
#SBATCH -J a_stitch
#SBATCH -o logs/%x-%j.out
# Track A reference run: LoRA-teach an open text model on Claude's page groupings, stitch the test pages, score.
# usage: sbatch slurm/track_a_teach_stitcher.sh Qwen/Qwen2.5-7B-Instruct q7      (expect block order ~0.55)
set -euo pipefail
source ${STARTER:-$HOME/cs224v-starter}/env.sh
python apps/text_sft.py --base $1 --data data/newspaper/teach_page_pairs.jsonl --out runs/stitch_$2 \
  --epochs 3 --max-len 16384 --rank 32
python ecpo/stitch.py data/newspaper/open_lines_test.jsonl preds/stitch_$2_test.jsonl --model $1 --adapter runs/stitch_$2
python eval/score_newspaper.py preds/stitch_$2_test.jsonl
