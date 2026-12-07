#!/bin/bash
#SBATCH --job-name=trl-train       # a short name for your job
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4          # CPU workers that load and resize images
#SBATCH --mem=48G                  # CPU memory (not GPU memory)
#SBATCH --gres=gpu:1               # GPUs. With more than 1, training uses all of them (data parallel)
#SBATCH --time=04:00:00            # hh:mm:ss. Ask for ~1.5x what you expect: shorter jobs start sooner
#SBATCH --output=logs/%x-%j.out    # log file: logs/<job-name>-<job-id>.out
##SBATCH --constraint=gpu80        # Della: 80 GB A100s (remove one # to turn on). See README.
##SBATCH --mail-type=end,fail
##SBATCH --mail-user=<YourNetID>@princeton.edu
#
# Usage:
#   sbatch train.slurm configs/my_config.yaml
#   sbatch train.slurm configs/my_config.yaml --resume       # continue from the last checkpoint
#   sbatch --qos=gpu-test --time=00:30:00 train.slurm configs/smoke_test.yaml   # Della fast lane

set -eo pipefail                   # stop on errors (not -u: it breaks conda activate)
cd "$SLURM_SUBMIT_DIR"

CONFIG=${1:?Usage: sbatch train.slurm <config.yaml> [--resume]}
shift
source job_env.sh
echo "Config: $CONFIG"

if [ "$NGPUS" -gt 1 ]; then
    accelerate launch --num_processes "$NGPUS" --num_machines 1 --mixed_precision bf16 \
        --main_process_port $((29500 + SLURM_JOB_ID % 1000)) train.py "$CONFIG" "$@"
else
    python train.py "$CONFIG" "$@"
fi
