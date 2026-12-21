#!/bin/bash
# Train the CNN on one Amarel GPU. Submit from the repository root:
#   sbatch scripts/train_cnn.slurm --run-name plateau_seed_42
# Arguments after the file name go to scripts/train_cnn.py.
#SBATCH --job-name=pcam-cnn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm-%j.out

set -euo pipefail
nvidia-smi
# --no-sources installs the GPU build of PyTorch instead of the CPU-only one.
uv run --no-sources python scripts/train_cnn.py "$@"
