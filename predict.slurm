#!/bin/bash
#SBATCH --job-name=trl-predict
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --constraint=gpu80        # Della: needed for 7B+ models in bf16
##SBATCH --mail-type=end,fail
##SBATCH --mail-user=<YourNetID>@princeton.edu
#
# Usage: everything after the script name is passed to predict.py, e.g.
#   sbatch predict.slurm configs/smoke_test.yaml --no-adapter
#   sbatch predict.slurm configs/smoke_test.yaml --adapter outputs/smoke_test/final
#   sbatch predict.slurm configs/htr_folder_example.yaml --adapter outputs/htr_folder_example/final --images new_img/
#
# A large collection: run it as a job array, e.g. 8 jobs that each take every 8th file.
# Each job gets --shard I/8 and --skip-done, so resubmitting the same command after a
# time-out only does the files that are still missing:
#   sbatch --array=1-8 predict.slurm configs/escriptorium_lines.yaml --adapter outputs/escriptorium_lines/final --xml data/new_export

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source job_env.sh

if [ -n "$SLURM_ARRAY_TASK_COUNT" ]; then  # a job array: give each job its own share of the files
    set -- "$@" --shard "$((SLURM_ARRAY_TASK_ID - SLURM_ARRAY_TASK_MIN + 1))/$SLURM_ARRAY_TASK_COUNT" --skip-done
fi

python predict.py "$@"
