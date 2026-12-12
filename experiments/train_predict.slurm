#!/bin/bash
#SBATCH --job-name=trl-train-predict
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#
# Train, then predict on one or more test configs in the same job (saves a queue wait per run).
# Used by the experiment scripts; not needed for ordinary use.
#
#   sbatch experiments/train_predict.slurm TRAIN.yaml ADAPTER BATCH TEST1.yaml OUT1.jsonl [TEST2.yaml OUT2.jsonl ...]

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source job_env.sh

CONFIG=${1:?config}; ADAPTER=${2:?adapter}; BATCH=${3:?batch}; shift 3
if [ ! -d "$ADAPTER" ]; then
    echo "Train: $CONFIG"
    python train.py "$CONFIG"
fi
while [ $# -ge 2 ]; do
    echo "Predict: $1 -> $2"
    python predict.py "$1" --adapter "$ADAPTER" --batch-size "$BATCH" --out "$2"
    shift 2
done
