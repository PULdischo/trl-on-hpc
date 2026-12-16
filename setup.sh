#!/bin/bash
# One-time setup on a Princeton Research Computing cluster (Adroit or Della).
# Run it on the login node, from inside the cloned repo:
#
#   bash setup.sh                         # finds your scratch folder from where the repo is
#   bash setup.sh --pi MM4 --name apjanco # Della: use /scratch/gpfs/MM4/apjanco
#   bash setup.sh --scratch /some/folder  # any other folder
set -e

# Your home folder has a small quota, so keep large files (conda packages,
# model weights, datasets) on /scratch instead.
#   Adroit: /scratch/network/<NetID>
#   Della:  /scratch/gpfs/<PI>/<your folder>, under your faculty sponsor's folder
#           (older accounts may have /scratch/gpfs/<NetID>)
PI="" NAME="" SCRATCH="${SCRATCH:-}"
while [ $# -gt 0 ]; do
    case "$1" in
        --pi)      PI=$2; shift 2 ;;
        --name)    NAME=$2; shift 2 ;;
        --scratch) SCRATCH=$2; shift 2 ;;
        *) echo "Unknown option: $1 (use --pi, --name or --scratch)"; exit 1 ;;
    esac
done

if [ -n "$PI" ]; then
    SCRATCH="/scratch/gpfs/$PI/${NAME:-$USER}"
elif [ -z "$SCRATCH" ]; then
    REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
    case "$REPO" in
        /scratch/network/"$USER"/*) SCRATCH="/scratch/network/$USER" ;;   # Adroit
        /scratch/gpfs/"$USER"/*)    SCRATCH="/scratch/gpfs/$USER" ;;      # Della, own folder
        /scratch/gpfs/*/*/*)                                              # Della, <PI>/<folder>
            SCRATCH=$(echo "$REPO" | cut -d/ -f1-5) ;;
        *)
            if   [ -d "/scratch/network/$USER" ]; then SCRATCH="/scratch/network/$USER"
            elif [ -d "/scratch/gpfs/$USER" ];    then SCRATCH="/scratch/gpfs/$USER"
            else
                echo "Could not find your scratch folder. Clone the repo inside it, or run"
                echo "  bash setup.sh --pi <PI> --name <your folder>   (Della: /scratch/gpfs/<PI>/<your folder>)"
                echo "  bash setup.sh --scratch <folder>"
                exit 1
            fi ;;
    esac
fi
if [ ! -d "$SCRATCH" ] || [ ! -w "$SCRATCH" ]; then
    echo "Scratch folder $SCRATCH does not exist or is not writable."
    echo "On Della, create your folder under your PI's: mkdir /scratch/gpfs/<PI>/<your folder>"
    exit 1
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

# uv download cache on scratch too, for those who install with uv instead of conda: a single
# torch install with its CUDA libraries is several GB and can fill a 50 GB home quota.
if ! grep -q "UV_CACHE_DIR=" "$HOME/.bashrc"; then
    echo "export UV_CACHE_DIR=$SCRATCH/.cache/uv" >> "$HOME/.bashrc"
fi
export UV_CACHE_DIR="$SCRATCH/.cache/uv"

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
