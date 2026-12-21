#!/bin/bash
# Robustness tests on one Amarel GPU. Submit from the repository root:
#   sbatch scripts/robustness.slurm --models plateau_seed_42 plateau_seed_43 plateau_seed_44
# Arguments after the file name go to scripts/robustness.py.
#SBATCH --job-name=pcam-robust
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/robustness-%j.out

set -euo pipefail
uv run --no-sources python scripts/robustness.py "$@"
