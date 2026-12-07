# Shared setup for train.slurm and predict.slurm (sourced, not run directly).

module purge
if [ -x .venv/bin/python ]; then
    source .venv/bin/activate          # if you installed with uv/venv instead of conda
else
    module load anaconda3/2026.7       # `module avail anaconda3` lists versions on your cluster
    conda activate trl
fi

# Compute nodes have no internet: use only what fetch.py downloaded on the login node.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0
export TOKENIZERS_PARALLELISM=false
[ -z "$HF_HOME" ] && echo "WARNING: HF_HOME is not set; using ~/.cache/huggingface. Run setup.sh."

NGPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
echo "Job $SLURM_JOB_ID on $(hostname) | GPUs: $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Della: some 40 GB "GPUs" are MIG slices of an A100. One slice is fine for a
# single-GPU job, but several slices can't talk to each other for multi-GPU training.
if [[ "$CUDA_VISIBLE_DEVICES" == *MIG-* ]] && [ "$NGPUS" -gt 1 ]; then
    echo "ERROR: got MIG slices; multi-GPU training needs whole cards."
    echo "Resubmit with --constraint=gpu80 or --constraint=\"gpu40&nomig\"."
    exit 1
fi
