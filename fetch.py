"""Download models and datasets on the LOGIN node, and upload results afterwards.

Compute nodes have no internet, so download everything before you submit a job:

    python fetch.py model Qwen/Qwen2-VL-7B-Instruct
    python fetch.py dataset HuggingFaceM4/ChartQA
    python fetch.py config configs/chartqa_qwen2vl_7b.yaml   # both at once, read from a config

After training, share the result (private by default):

    python fetch.py to-hub outputs/chartqa_qwen2vl_7b/final <hf-username>/qwen2vl-7b-chartqa
"""

from __future__ import annotations

import os
from pathlib import Path

import typer
from huggingface_hub import HfApi, snapshot_download

app = typer.Typer(help=__doc__, no_args_is_help=True)


def _check_online():
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        print("HF_HUB_OFFLINE=1 is set. Run `unset HF_HUB_OFFLINE` (and use the login node).")
        raise typer.Exit(1)
    print(f"Hugging Face cache: {os.environ.get('HF_HOME') or '~/.cache/huggingface (set HF_HOME to use scratch!)'}")


@app.command()
def model(repo_id: str):
    """Download a model (weights, processor, chat template) into the HF cache."""
    _check_online()
    path = snapshot_download(repo_id, repo_type="model")
    print(f"Downloaded {repo_id} -> {path}")


@app.command()
def dataset(repo_id: str, config_name: str = typer.Option(None, "--config-name", help="Dataset subset, if any")):
    """Download a dataset and prepare it in the cache so it loads offline."""
    _check_online()
    from datasets import load_dataset

    ds = load_dataset(repo_id, config_name)
    print(f"Downloaded {repo_id}: {ds}")


@app.command()
def config(path: Path):
    """Download the model and (if it comes from the Hub) the dataset named in a config file."""
    from common import load_config

    cfg = load_config(path)
    model(cfg["model"]["name"])
    if cfg["data"].get("source", "hub") == "hub":
        dataset(cfg["data"]["name"], cfg["data"].get("config"))
    else:
        print(f"Data comes from the local folder {cfg['data']['path']}, nothing to download.")


@app.command("to-hub")
def to_hub(
    folder: Path = typer.Argument(..., help="e.g. outputs/<run>/final, or a merged model folder"),
    repo_id: str = typer.Argument(..., help="<hf-username>/<repo-name>"),
    public: bool = typer.Option(False, help="Make the repo public (default: private)"),
):
    """Upload a trained adapter or merged model to the Hugging Face Hub."""
    _check_online()
    api = HfApi()
    api.create_repo(repo_id, private=not public, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, ignore_patterns=["checkpoint-*"])
    print(f"Uploaded {folder} to https://huggingface.co/{repo_id} ({'public' if public else 'private'})")


if __name__ == "__main__":
    app()
