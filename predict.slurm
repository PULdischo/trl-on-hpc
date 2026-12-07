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

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source job_env.sh

python predict.py "$@"
