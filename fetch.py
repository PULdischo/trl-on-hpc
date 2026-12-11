"""Download models and datasets on the LOGIN node, and upload results afterwards.

Compute nodes have no internet, so download everything before you submit a job:

    python fetch.py model Qwen/Qwen2-VL-7B-Instruct
    python fetch.py dataset HuggingFaceM4/ChartQA
    python fetch.py config configs/chartqa_qwen2vl_7b.yaml   # both at once, read from a config

Transcription data from eScriptorium / Transkribus users (ALTO or PAGE XML):

    python find_data.py --language Spanish --from 1500 --to 1700   # search HTR-United and CHURRO
    python fetch.py htr-united --language fra --format alto        # search HTR-United only
    python fetch.py zenodo 10.5281/zenodo.13757440 data/transcriboquest   # download + unzip

After training, share the result (private by default):

    python fetch.py to-hub outputs/chartqa_qwen2vl_7b/final <hf-username>/qwen2vl-7b-chartqa
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
import zipfile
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
def dataset(
    repo_id: str,
    config_name: str = typer.Option(None, "--config-name", help="Dataset subset, if any"),
    data_files: str = typer.Option(None, help='Only some files, as JSON: \'{"train": ["data/train-00001-of-00101.parquet"]}\''),
):
    """Download a dataset and prepare it in the cache so it loads offline."""
    _check_online()
    from datasets import load_dataset

    if data_files:  # only some files, e.g. a CHURRO subset written by find_data.py
        from data import hub_data_files

        files = hub_data_files(repo_id, json.loads(data_files) if isinstance(data_files, str) else data_files)
        ds = load_dataset("parquet", data_files=files)
    else:
        ds = load_dataset(repo_id, config_name)
    print(f"Downloaded {repo_id}: {ds}")


@app.command()
def config(path: Path):
    """Download the model and every Hub dataset named in a config file."""
    from common import load_config

    cfg = load_config(path)
    model(cfg["model"]["name"])
    for src in cfg["data"].get("sources") or [cfg["data"]]:
        if src.get("source", "hub") == "hub":
            dataset(src["name"], src.get("config"), src.get("data_files"))
        else:
            print(f"Data comes from the local folder {src['path']}, nothing to download.")
            if not Path(src["path"]).exists():
                print(f"WARNING: {src['path']} does not exist yet.")


HTR_UNITED_CATALOG = "https://raw.githubusercontent.com/HTR-United/htr-united/master/catalog.json"


def _get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "trl-on-hpc"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _as_list(x):
    return x if isinstance(x, list) else [x] if x else []


@app.command("htr-united")
def htr_united(
    search: str = typer.Argument(None, help="Words to look for in the title, description or project"),
    language: str = typer.Option(None, help="ISO 639-3 code, e.g. fra, lat, deu, eng, spa"),
    format: str = typer.Option(None, help="alto or page"),
    script: str = typer.Option(None, help="ISO 15924 code, e.g. Latn, Hebr, Arab"),
):
    """Search the HTR-United catalog of shared transcription datasets (https://htr-united.github.io)."""
    catalog = _get_json(HTR_UNITED_CATALOG)
    hits = []
    for entry in catalog.values():
        text = " ".join(str(entry.get(k, "")) for k in ("title", "description", "project-name")).lower()
        if search and search.lower() not in text:
            continue
        if language and language.lower() not in [str(x).lower() for x in _as_list(entry.get("language"))]:
            continue
        if format and format.lower() not in str(entry.get("format", "")).lower():
            continue
        scripts = [s.get("iso", "") if isinstance(s, dict) else str(s) for s in _as_list(entry.get("script"))]
        if script and script.lower() not in [x.lower() for x in scripts]:
            continue
        hits.append((entry, scripts))

    for entry, scripts in hits:
        url = str(entry.get("url", ""))
        if "zenodo" in url:
            how = f"python fetch.py zenodo {url} data/<name>"
        elif "github.com" in url or "gitlab" in url:
            how = f"git clone --depth 1 {url} data/<name>"
        else:
            how = f"download from {url}"
        volume = ", ".join(f"{v.get('count')} {v.get('metric')}" for v in _as_list(entry.get("volume")) if isinstance(v, dict))
        licenses = ", ".join(lic.get("name", "") for lic in _as_list(entry.get("license")) if isinstance(lic, dict))
        print(f"\n{entry.get('title')}")
        print(f"  {entry.get('format')} | language: {', '.join(_as_list(entry.get('language')))} | "
              f"script: {', '.join(scripts)} | {volume} | license: {licenses or '?'}")
        print(f"  {how}")
    print(f"\n{len(hits)} of {len(catalog)} datasets match. Check each dataset's license before you use it.")


@app.command()
def zenodo(
    record: str = typer.Argument(..., help="Zenodo DOI (10.5281/zenodo.123), record URL or record number"),
    dest: Path = typer.Argument(..., help="Folder to put the files in, e.g. data/my_dataset"),
):
    """Download every file of a Zenodo record (e.g. an HTR-United dataset) and unzip the .zip files."""
    m = re.search(r"zenodo\.(\d+)", record) or re.search(r"records?/(\d+)", record) or re.fullmatch(r"(\d+)", record)
    if not m:
        raise typer.BadParameter(f"Can't find a Zenodo record number in {record!r}")
    meta = _get_json(f"https://zenodo.org/api/records/{m.group(1)}")  # follows concept-DOI redirects
    print(f"{meta['metadata']['title']}  (license: {meta['metadata'].get('license', {}).get('id', '?')})")
    dest.mkdir(parents=True, exist_ok=True)
    from tqdm import tqdm

    for f in meta.get("files", []):
        target = dest / Path(f["key"]).name
        if not target.exists() or target.stat().st_size != f["size"]:
            with urllib.request.urlopen(f["links"]["self"], timeout=120) as r, open(target, "wb") as out, tqdm(
                total=f["size"], unit="B", unit_scale=True, desc=target.name
            ) as bar:
                while chunk := r.read(1 << 20):
                    out.write(chunk)
                    bar.update(len(chunk))
        if target.suffix.lower() == ".zip":
            with zipfile.ZipFile(target) as z:
                # Records often ship page.zip and alto.zip with the same file names: unpacked into one
                # folder, the second would overwrite the first. Unpack a clashing zip into its own folder.
                clash = any((dest / n).is_file() for n in z.namelist() if not n.endswith("/"))
                into = dest / target.stem if clash else dest
                z.extractall(into)  # zipfile drops absolute paths and '..' from member names
            target.unlink()
            print(f"Unzipped {target.name}" + (f" into {into.name}/ (its file names clash with another zip's)" if clash else ""))
    source = {"doi": meta.get("doi"), "url": meta.get("links", {}).get("html") or f"https://zenodo.org/records/{m.group(1)}",
              "title": meta["metadata"]["title"], "license": meta["metadata"].get("license", {}).get("id")}
    (dest / ".source.json").write_text(json.dumps(source, indent=2) + "\n")  # read by manifest.py
    print(f"Done: {dest}")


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
