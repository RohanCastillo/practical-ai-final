#!/bin/bash
# Learning-rate sweep: one GPU job per rate, all with the same seed and data,
# so only the learning rate differs. Submit from the repository root:
#   sbatch scripts/lr_sweep.slurm
# Each run saves models/lr_<rate>.pt and results/lr_<rate>.yaml.
#SBATCH --job-name=pcam-lr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=results/lr_sweep-%A_%a.out

set -euo pipefail
learning_rates=(0.0001 0.0003 0.001 0.003)
learning_rate=${learning_rates[$SLURM_ARRAY_TASK_ID]}
uv run --no-sources python scripts/train_cnn.py \
  --run-name "lr_${learning_rate}" --set "learning_rate=${learning_rate}"
