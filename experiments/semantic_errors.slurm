#!/bin/bash
#SBATCH --job-name=misnomer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Count plausible-word substitutions (misnomer) in prediction files, on a GPU.
#   sbatch experiments/semantic_errors.slurm experiments/predictions/api/en_cursive/*__k0.jsonl
#   sbatch experiments/semantic_errors.slurm --multilingual --dictionary fr FILE...
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source job_env.sh
python experiments/semantic_errors.py "$@"
