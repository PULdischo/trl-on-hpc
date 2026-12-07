#!/bin/bash
# One-time setup on a Princeton Research Computing cluster (Adroit or Della).
# Run it on the login node, from inside the cloned repo:   bash setup.sh
set -e

# Your home folder has a small quota, so keep large files (conda packages,
# model weights, datasets) on /scratch instead.
if [ -d "/scratch/network/$USER" ]; then
    SCRATCH="/scratch/network/$USER"   # Adroit
else
    SCRATCH="/scratch/gpfs/$USER"      # Della, Stellar, Tiger
fi
echo "Using scratch folder: $SCRATCH"

# Move a folder from $HOME to scratch and leave a link behind.
link_to_scratch() {
    local name=$1
    mkdir -p "$SCRATCH/$name"
    if [ -d "$HOME/$name" ] && [ ! -L "$HOME/$name" ]; then
        rsync -au "$HOME/$name/" "$SCRATCH/$name/"
        rm -rf "${HOME:?}/$name"
    fi
    if [ ! -e "$HOME/$name" ]; then
        mkdir -p "$(dirname "$HOME/$name")"
        ln -s "$SCRATCH/$name" "$HOME/$name"
    fi
}
link_to_scratch .conda
link_to_scratch .triton
link_to_scratch .cache/pip

# Hugging Face cache (models + datasets) on scratch
if ! grep -q "HF_HOME=" "$HOME/.bashrc"; then
    echo "export HF_HOME=$SCRATCH/.cache/huggingface" >> "$HOME/.bashrc"
fi
export HF_HOME="$SCRATCH/.cache/huggingface"

module load anaconda3/2026.7        # `module avail anaconda3` lists versions on your cluster
if conda env list | grep -q "^trl "; then
    conda env update -n trl -f environment.yml --prune
else
    conda env create -f environment.yml
fi

echo
echo "Done. Next:"
echo "  source ~/.bashrc"
echo "  conda activate trl"
echo "  python fetch.py config configs/smoke_test.yaml"
echo "  sbatch train.slurm configs/smoke_test.yaml"
