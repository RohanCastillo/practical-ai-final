#!/bin/bash
# Sweep one setting in configs/cnn.yaml: one GPU job per value, everything else
# fixed. Submit from the repository root with one array task per value:
#   sbatch --array=0-1 scripts/sweep.slurm dropout 0.5 0.7
#   sbatch --array=0-3 scripts/sweep.slurm learning_rate 0.0001 0.0003 0.001 0.003
# Each run saves models/<setting>_<value>.pt and results/<setting>_<value>.yaml.
#SBATCH --job-name=pcam-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/sweep-%A_%a.out

set -euo pipefail
setting=$1
values=("${@:2}")
value=${values[$SLURM_ARRAY_TASK_ID]}
uv run --no-sources python scripts/train_cnn.py \
  --run-name "${setting}_${value}" --set "${setting}=${value}"
