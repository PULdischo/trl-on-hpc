#!/bin/bash
# Align OICEN-HTR ground truth (CodWorm = AM 242 fol, MB = AM 132 fol) to handrit.is images.
# CPU only. Fetch the images first on a login/vis node (see handrit.py's docstring), then:
#     sbatch experiments/align_oicen.slurm
#SBATCH --job-name=oicen-align
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

rm -f data/oicen/gt_aligned/CodWorm/align_scores.tsv data/oicen/gt_aligned/MB/align_scores.tsv  # appended to
python handrit.py align data/oicen/gt/CodWorm data/oicen/gt_aligned/CodWorm data/oicen/gt_aligned/CodWorm \
    --name "{n:04d}.jpg"
python handrit.py align data/oicen/gt/MB data/oicen/gt_aligned/MB data/oicen/gt_aligned/MB \
    --name "{n:04d}.jpg" --number "fol-(\d+)" --aspect 1
python handrit.py check data/oicen/gt_aligned/CodWorm
python handrit.py check data/oicen/gt_aligned/MB
