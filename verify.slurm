#!/bin/bash
#SBATCH --job-name=trl-verify
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# ocr-decision-0.8b is small (0.8B): any GPU will do, including a MIG slice, so no --constraint.
#
# Usage: everything after the script name is passed to verify.py, e.g.
#   sbatch --qos=gpu-test verify.slurm predictions predictions/run.jsonl --config configs/my.yaml
#   sbatch --qos=gpu-test verify.slurm data configs/my.yaml --split train
# Fetch the model first, on the login node:  python fetch.py model davanstrien/ocr-decision-0.8b

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source job_env.sh

python verify.py "$@"
