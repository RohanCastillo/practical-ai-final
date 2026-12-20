#!/bin/bash
# Final test-set scores on one Amarel GPU. Submit once, from the repository root:
#   sbatch scripts/evaluate_test.slurm --models plateau_seed_42 plateau_seed_43 plateau_seed_44
# Arguments after the file name go to scripts/evaluate_test.py.
#SBATCH --job-name=pcam-test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/evaluate_test-%j.out

set -euo pipefail
uv run --no-sources python scripts/evaluate_test.py "$@"
