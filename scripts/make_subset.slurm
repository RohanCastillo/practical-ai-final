#!/bin/bash
# Save the seeded 20,000-patch training subset for CPU work on the Chromebook.
# Needs the full training images in data/raw. Submit from the repository root:
#   sbatch scripts/make_subset.slurm
# Then copy data/processed/ to the Chromebook with rsync.
#SBATCH --job-name=pcam-subset
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/subset-%j.out

set -euo pipefail
uv run --no-sources python -c "
from pcam_robustness.data import load_config, make_train_subset
config = load_config('data')
make_train_subset(config['train_subset_size'], config['seed'])
"
