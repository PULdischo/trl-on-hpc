#!/bin/bash
# Run ocr-decision-0.8b over the experiment's page-level predictions and some training data,
# then pool the results:   sbatch --qos=gpu-test --time=01:00:00 experiments/verify_checks.sh
#SBATCH --job-name=lc-verify
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source job_env.sh

for curve in es_handwriting en_print; do
    todo=()
    for f in experiments/predictions/$curve/*.jsonl; do
        [[ $f == *.verify.jsonl ]] && continue
        [ -e "${f%.jsonl}.verify.jsonl" ] || todo+=("$f")
    done
    [ ${#todo[@]} -gt 0 ] && python verify.py predictions "${todo[@]}" --config experiments/configs/$curve/n0_s1.yaml
done
python verify.py report experiments/predictions/*/*.verify.jsonl --out experiments/verify_report.json

# Training data: 300 Spanish CHURRO pages, all CREMMA pages
[ -e checks/n1000_s1__train.jsonl ] || python verify.py data experiments/configs/es_handwriting/n1000_s1.yaml --limit 300
[ -e checks/cremma_pages_check__train.jsonl ] || python verify.py data experiments/configs/cremma_pages_check.yaml
