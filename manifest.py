"""Record which data a model was trained and tested on: references only, no images or text.

``write_manifest`` writes, next to the trained adapter:

* ``training_data.json``  – one entry per data source: where it came from (Hub repo and
  commit, Git remote and commit, Zenodo DOI, local path), license, filters, and counts.
* ``training_data.jsonl`` – one line per example and split, with a stable reference:
  a CHURRO ``example_id``, a Hub row number, an XML file + line/region box, or an image path.

``model_card_section`` turns the summary into a Markdown section for the adapter's README.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
META_COLUMNS = ["example_id", "dataset_id", "_row", "source", "crop"]
KNOWN_LICENSES = {"stanford-oval/churro-dataset": "Research use only (see the dataset card)"}


def _hub_cache_dir(repo: str) -> Path:
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return home / "hub" / f"datasets--{repo.replace('/', '--')}"


def _hub_source(cfg: dict) -> dict:
    repo = cfg["name"]
    info = {"type": "hub", "repo": repo, "url": f"https://huggingface.co/datasets/{repo}"}
    cache = _hub_cache_dir(repo)
    ref = cache / "refs" / (cfg.get("revision") or "main")
    if ref.exists():  # the exact commit that was downloaded
        sha = ref.read_text().strip()
        info["revision"] = sha
        info["url"] = f"https://huggingface.co/datasets/{repo}/tree/{sha}"
        card = cache / "snapshots" / sha / "README.md"
        if card.exists():
            text = card.read_text(errors="ignore")
            if text.startswith("---"):
                import yaml

                try:
                    meta = yaml.safe_load(text.split("---")[1]) or {}
                    if meta.get("license"):
                        info["license"] = meta["license"]
                except yaml.YAMLError:
                    pass
    info.setdefault("license", KNOWN_LICENSES.get(repo, "see the dataset card"))
    for key in ("config", "train_split", "eval_split", "test_split", "data_files", "filters", "exclude"):
        if cfg.get(key):
            info[key] = cfg[key]
    return info


def _git(path: Path, *args) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _origin(path: Path) -> dict:
    """Where a local folder came from: a .source.json (fetch.py zenodo) or a Git clone."""
    for p in [path, *path.parents]:
        if (p / ".source.json").exists():
            return json.loads((p / ".source.json").read_text())
        if p == REPO_ROOT or p == p.parent:
            break
    top = _git(path, "rev-parse", "--show-toplevel")
    if top and Path(top).resolve() != REPO_ROOT:  # a clone of its own, e.g. an HTR-United repo
        remote = _git(path, "remote", "get-url", "origin")
        commit = _git(path, "rev-parse", "HEAD")
        origin = {"git": remote, "commit": commit}
        if remote and "github.com" in remote and commit:
            base = remote.removesuffix(".git")
            origin["url"] = f"{base}/tree/{commit}/{Path(path).resolve().relative_to(Path(top).resolve())}"
        return origin
    return {"local": "not from a known public source"}


def _htr_united_card(path: Path) -> dict:
    """Title, license and authors from an HTR-United dataset's htr-united.yml, if there is one."""
    import yaml

    for p in [path, *path.parents]:
        card = p / "htr-united.yml"
        if card.exists():
            try:
                meta = yaml.safe_load(card.read_text()) or {}
            except yaml.YAMLError:
                return {}
            lic = meta.get("license")
            lics = lic if isinstance(lic, list) else [lic] if lic else []
            names = [f"{a.get('name', '')} {a.get('surname', '')}".strip() for a in meta.get("authors") or []]
            return {k: v for k, v in {
                "title": meta.get("title"),
                "license": ", ".join(x.get("name", "") for x in lics if isinstance(x, dict)) or None,
                "authors": "; ".join(n for n in names if n) or None,
            }.items() if v}  # fmt: skip
        if p == REPO_ROOT or p == p.parent:
            break
    return {}


def _local_source(cfg: dict) -> dict:
    path = Path(cfg["path"])
    info = {"type": cfg.get("source", "folder"), "path": str(path), **_origin(path.resolve()),
            **_htr_united_card(path.resolve())}
    for key in ("unit", "include_types", "exclude_types", "xml_exclude", "mask_lines", "prompt", "exclude"):
        if key in cfg:
            info[key] = cfg[key]
    return info


def describe_source(cfg: dict) -> dict:
    return _hub_source(cfg) if cfg.get("source", "hub") == "hub" else _local_source(cfg)


def _ref(row: dict, kind: str) -> dict:
    if kind == "hub":
        if row.get("example_id"):
            return {"example_id": row["example_id"]}
        return {"row": row.get("_row")}
    ref = {"file": row.get("source")}
    if row.get("crop"):
        ref["box"] = [round(v) for v in row["crop"]]
    return ref


def _meta_view(ds):
    cols = [c for c in META_COLUMNS if c in ds.column_names]
    return ds.select_columns(cols) if cols else None


def write_manifest(splits: dict, data_cfg: dict, out_dir: Path) -> dict:
    from data import MixedRows

    shared = {k: v for k, v in data_cfg.items() if k != "sources"}
    configs = [shared | s for s in data_cfg["sources"]] if data_cfg.get("sources") else [shared]
    sources = [describe_source(c) | {"id": i, "examples": {}} for i, c in enumerate(configs)]
    kinds = ["hub" if c.get("source", "hub") == "hub" else "local" for c in configs]

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "training_data.jsonl").open("w") as f:
        for split, rows in splits.items():
            if isinstance(rows, MixedRows):
                views = [_meta_view(ds) for ds, _ in rows.parts]
                items = ((p, views[p][j] if views[p] is not None else {}) for p, j in rows.index)
            else:
                view = _meta_view(rows)
                items = ((0, view[j] if view is not None else {}) for j in range(len(rows)))
            for p, meta in items:
                sources[p]["examples"][split] = sources[p]["examples"].get(split, 0) + 1
                f.write(json.dumps({"split": split, "source": p, **_ref(meta, kinds[p])}, ensure_ascii=False) + "\n")

    summary = {
        "about": "References to the data this model was trained and evaluated on. No images or text are included.",
        "examples_file": "training_data.jsonl",
        "sources": sources,
    }
    (out_dir / "training_data.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def model_card_section(summary: dict) -> str:
    lines = ["", "", "## Training data", "",
             "This adapter was fine-tuned with [trl-on-hpc](https://github.com/PULdischo/trl-on-hpc). "
             "`training_data.json` lists the data sources, and `training_data.jsonl` lists every example "
             "used for training, evaluation and testing, as references (no images or text).", "",
             "| Source | Where from | License | Examples |", "|---|---|---|---|"]  # fmt: skip
    for s in summary["sources"]:
        name = s.get("title") or s.get("repo") or s.get("path")
        where = s.get("url") or s.get("doi") or s.get("git") or s.get("local", "")
        if where.startswith("http"):
            where = f"[link]({where})"
        counts = ", ".join(f"{k}: {v}" for k, v in s["examples"].items())
        lines.append(f"| {name} | {where} | {s.get('license', 'unknown')} | {counts} |")
    return "\n".join(lines) + "\n"
