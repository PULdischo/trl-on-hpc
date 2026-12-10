"""Load training data and turn each row into a chat-formatted example.

Three kinds of data source are supported (set `data.source` in your config), and
several can be combined with a ``data.sources:`` list:

* ``hub``    – a dataset on the Hugging Face Hub (download it first on the
               login node with ``python fetch.py dataset <repo>``).
* ``xml``    – ALTO or PAGE XML files with their page images, as exported from
               eScriptorium or Transkribus, or downloaded from HTR-United
               (https://htr-united.github.io). Train on whole pages, regions or lines.
* ``folder`` – a local folder of images. Responses come either from a
               ``metadata.jsonl`` file or from a text file with the same name
               as each image (``0001.jpg`` + ``0001.md``). That second layout
               is exactly what https://github.com/PULdischo/vlms-on-hpc writes,
               so you can correct its OCR output and fine-tune on it.

Every row ends up as::

    {"images": [PIL.Image], "messages": [system?, user(image + prompt), assistant(response)]}
"""

from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from PIL import Image, ImageDraw, ImageFile

# Archival scans are often huge; don't refuse them, and tolerate truncated files.
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
TEXT_EXTENSIONS = (".md", ".txt")

try:  # Let PIL open iPhone photos if pillow-heif is installed.
    from pillow_heif import register_heif_opener

    register_heif_opener()
    IMAGE_EXTENSIONS |= {".heic", ".heif"}
except ImportError:
    pass


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
# Every source is turned into these columns, so sources can be combined:
CANONICAL = ["image", "prompt", "response", "crop", "polygon", "page_size", "source"]
LIMITS = (("train", "max_train_samples"), ("eval", "max_eval_samples"), ("test", "max_test_samples"))


# read by Formatter from the top of `data:` only, so they cannot differ between sources
SHARED_ONLY = {"max_image_size", "system_prompt", "churro_output"}


def load_splits(data_cfg: dict) -> DatasetDict:
    """Return a DatasetDict with any of the keys ``train``, ``eval``, ``test``.

    ``data`` is either one source, or has a ``sources:`` list. Settings outside the
    list (system_prompt, max_image_size, ...) apply to every source; settings inside
    a source (including max_train_samples) apply to that source only.
    """
    shared = {k: v for k, v in data_cfg.items() if k != "sources"}
    sources = data_cfg.get("sources")
    if not sources:
        return _limit(_load_source(shared), data_cfg)

    for i, src in enumerate(sources):
        ignored = sorted(set(src) & SHARED_ONLY)
        if ignored:
            print(f"  WARNING: source {i + 1} sets {', '.join(ignored)}, which only work outside `sources:` "
                  "(they apply to every source); this setting is ignored")
    parts: dict[str, list] = {}
    for i, src in enumerate(sources):
        cfg = {k: v for k, v in shared.items() if k not in dict(LIMITS).values()} | src
        splits = _limit(_load_source(cfg), src)
        print(f"  source {i + 1} ({cfg.get('name') or cfg.get('path')}): "
              + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
        for name, ds in splits.items():
            parts.setdefault(name, []).append((ds, {"prompt": default_prompt(cfg)}))
    merged = {}
    for name, dss in parts.items():
        rows = MixedRows(dss)
        merged[name] = rows if name == "train" else rows.shuffle(seed=data_cfg.get("seed", 42))
    return _limit(merged, data_cfg)


class MixedRows:
    """Several datasets read as one, without copying them (images stay where they are).

    Each source fills in its own defaults (e.g. its prompt) for columns it doesn't have.
    Supports what training and prediction need: len, indexing, iteration, select, shuffle.
    """

    def __init__(self, parts: list[tuple], index: list[tuple[int, int]] | None = None):
        self.parts = parts
        self.index = index if index is not None else [(p, j) for p, (ds, _) in enumerate(parts) for j in range(len(ds))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        p, j = self.index[i]
        ds, defaults = self.parts[p]
        row = dict(ds[j])
        for k, v in defaults.items():
            if row.get(k) is None:
                row[k] = v
        return row

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def select(self, indices):
        return MixedRows(self.parts, [self.index[i] for i in indices])

    def shuffle(self, seed: int = 42):
        order = list(range(len(self)))
        random.Random(seed).shuffle(order)
        return self.select(order)

    def for_trainer(self, split: str) -> Dataset:
        """TRL needs a real Dataset: give it row numbers, and let the collator fetch the rows."""
        return Dataset.from_dict({"_split": [split] * len(self), "_ref": list(range(len(self)))})

    @property
    def column_names(self):
        return sorted({c for ds, _ in self.parts for c in ds.column_names} | {"prompt"})


def _limit(splits: DatasetDict, cfg: dict) -> DatasetDict:
    """Apply max_*_samples. Training examples are drawn at random (``subset_seed``, default
    ``seed``); with the same seed, a smaller subset is always part of a larger one."""
    for name, key in LIMITS:
        if name in splits and cfg.get(key) and cfg[key] < len(splits[name]):
            ds = splits[name]
            if name == "train":
                ds = ds.shuffle(seed=cfg.get("subset_seed", cfg.get("seed", 42)))
            splits[name] = ds.select(range(cfg[key]))
    return splits


def _load_source(cfg: dict) -> DatasetDict:
    source = cfg.get("source", "hub")
    if source == "hub":
        splits = _load_hub(cfg)
    elif source == "folder":
        splits = _load_folder(cfg)
    elif source in ("xml", "alto", "page"):
        splits = _load_xml(cfg)
    else:
        raise ValueError(f"data.source must be 'hub', 'folder' or 'xml', got {source!r}")
    splits = DatasetDict({k: _canonical(v, cfg) for k, v in splits.items()})
    return _exclude(splits, cfg["exclude"]) if cfg.get("exclude") else splits


def row_id(row: dict) -> str:
    """A stable id for an example: CHURRO example_id, XML file (+ box for lines/regions), image
    path, or row number. ``verify.py data`` writes these; ``exclude:`` reads them."""
    if row.get("example_id"):
        return str(row["example_id"])
    if row.get("source"):
        return row["source"] + (f"#{','.join(str(round(v)) for v in row['crop'])}" if row.get("crop") else "")
    if isinstance(row.get("image"), str):
        return row["image"]
    return f"row:{row.get('_row')}"


def _exclude(splits: DatasetDict, exclude) -> DatasetDict:
    """Drop examples listed in ``exclude:`` (a list, or a text file with one id per line).
    An XML file name excludes every line or region of that page."""
    ids = exclude if isinstance(exclude, list) else Path(exclude).read_text().split("\n")
    ids = {i.strip() for i in ids if i.strip()}
    pages = {i.split("#")[0] for i in ids}
    out = {}
    for name, ds in splits.items():
        cols = [c for c in ("example_id", "source", "crop", "image", "_row") if c in ds.column_names]
        if "image" in cols and ds.features["image"].dtype != "string":
            cols.remove("image")  # decoded images, not paths: never read them just to filter
        keep = [i for i, r in enumerate(ds.select_columns(cols)) if row_id(r) not in ids
                and r.get("source", "") not in pages]  # fmt: skip
        if len(keep) < len(ds):
            print(f"  {name}: excluded {len(ds) - len(keep)} of {len(ds)} examples listed in exclude:")
            ds = ds.select(keep)
        out[name] = ds
    return DatasetDict(out)


def _canonical(ds: Dataset, cfg: dict) -> Dataset:
    """Rename the source's columns to CANONICAL names and drop the rest (no data is copied).
    Sources without a prompt column get their prompt from the config (see default_prompt)."""
    rename = {
        cfg.get("image_column", "image"): "image",
        cfg.get("response_column", "response"): "response",
    }
    if cfg.get("prompt_column") or "prompt" in ds.column_names:
        rename[cfg.get("prompt_column", "prompt")] = "prompt"
    missing = [c for c in rename if c not in ds.column_names]
    if missing:
        raise ValueError(f"Column(s) {missing} not found. Available: {ds.column_names}. "
                         "Set data.image_column / response_column / prompt_column.")
    extra = CANONICAL + ["example_id", "dataset_id", "_row"]  # the last three are only for the manifest
    keep = list(rename) + [c for c in extra if c in ds.column_names and c not in rename]
    return ds.select_columns(keep).rename_columns({k: v for k, v in rename.items() if k != v})


def hub_data_files(repo: str, data_files: dict) -> dict[str, list[str]]:
    """Download (or, offline, find in the cache) only the listed files of a Hub dataset.

    Returns local paths. Loading local files gives the same result on the login node
    and on offline compute nodes, which Hub ``data_files`` patterns do not.
    """
    from huggingface_hub import snapshot_download

    patterns = {k: v if isinstance(v, list) else [v] for k, v in data_files.items()}
    root = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=[p for v in patterns.values() for p in v]))
    local = {k: sorted({str(f) for p in v for f in root.glob(p)}) for k, v in patterns.items()}
    missing = [k for k, v in local.items() if not v]
    if missing:
        raise FileNotFoundError(f"No cached files for split(s) {missing} of {repo}. "
                                "Run `python fetch.py config <config>` on the login node first.")
    return local


def _load_hub(cfg: dict) -> DatasetDict:
    local = hub_data_files(cfg["name"], cfg["data_files"]) if cfg.get("data_files") else None
    splits = {}
    for name in ("train", "eval", "test"):
        split = cfg.get(f"{name}_split")
        if split:
            if local:  # only some files of the dataset (e.g. a CHURRO subset)
                ds = load_dataset("parquet", data_files=local, split=split)
            else:
                ds = load_dataset(cfg["name"], cfg.get("config"), split=split)
            if "example_id" not in ds.column_names:  # remember each row's position, for the manifest
                ds = ds.add_column("_row", list(range(len(ds))))
            if cfg.get("filters"):
                n = len(ds)
                ds = _filter(ds, cfg["filters"])
                print(f"  {name}: kept {len(ds)} of {n} rows matching {cfg['filters']}")
            splits[name] = ds
    return DatasetDict(splits)


def _filter(ds: Dataset, filters: dict | list[dict]) -> Dataset:
    """Keep rows whose columns match, e.g. ``{main_language: [French, Latin], document_type: handwriting}``.

    A list of such dicts keeps rows matching ANY of them (find_data.py writes one per
    matching collection). A cell holding a JSON list (like CHURRO's ``languages``)
    matches if any item does. Only the filtered columns are read, so this is fast.
    """
    groups = filters if isinstance(filters, list) else [filters]
    cols = sorted({c for g in groups for c in g})
    allowed = [{c: {str(v) for v in (g[c] if isinstance(g[c], list) else [g[c]])} for c in g} for g in groups]

    def match(value, ok):
        if isinstance(value, str) and value.startswith("["):
            try:
                return any(str(v) in ok for v in json.loads(value))
            except ValueError:
                pass
        if isinstance(value, list):
            return any(str(v) in ok for v in value)
        return str(value) in ok

    def keep(*columns):
        out = []
        for row in zip(*columns):
            values = dict(zip(cols, row))
            out.append(any(all(match(values[c], ok) for c, ok in g.items()) for g in allowed))
        return out

    return ds.filter(keep, input_columns=cols, batched=True, batch_size=10_000)


def _load_folder(data_cfg: dict) -> DatasetDict:
    root = Path(data_cfg["path"])
    if not root.is_dir():
        raise FileNotFoundError(f"data.path {root} is not a folder")

    metadata = root / "metadata.jsonl"
    rows: list[dict[str, Any]] = []
    if metadata.exists():
        with metadata.open() as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    row["image"] = str(root / row.pop("file_name"))
                    rows.append(row)
    else:
        for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
            for ext in TEXT_EXTENSIONS:
                txt = img.with_suffix(ext)
                if txt.exists():
                    rows.append({"image": str(img), "response": txt.read_text().strip()})
                    break
    if not rows:
        raise ValueError(
            f"No training pairs found in {root}. Add a metadata.jsonl, or put a .md/.txt "
            "file next to each image with the same name (0001.jpg + 0001.md)."
        )

    # Use explicit splits from metadata.jsonl if present, else split randomly.
    if any("split" in r for r in rows):
        by_split: dict[str, list] = {}
        for r in rows:
            by_split.setdefault(r.get("split", "train"), []).append(r)
        return DatasetDict({k: Dataset.from_list(v) for k, v in by_split.items()})

    splits = _random_split(rows, data_cfg)
    print(f"Split {len(rows)} pairs into " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    return DatasetDict({k: Dataset.from_list(v) for k, v in splits.items()})


def _random_split(items: list, data_cfg: dict) -> dict[str, list]:
    items = list(items)
    random.Random(data_cfg.get("seed", 42)).shuffle(items)
    n_eval = int(len(items) * data_cfg.get("eval_fraction", 0.1))
    n_test = int(len(items) * data_cfg.get("test_fraction", 0.1))
    splits = {"train": items[n_eval + n_test:]}
    if n_eval:
        splits["eval"] = items[:n_eval]
    if n_test:
        splits["test"] = items[n_eval:n_eval + n_test]
    return splits


def _load_xml(data_cfg: dict) -> DatasetDict:
    """ALTO / PAGE XML + images. Pages (not lines) are split, so no page is in two splits."""
    from htr_xml import find_pages, page_split, page_to_rows

    root = Path(data_cfg["path"])
    pages = find_pages(data_cfg)
    named = {p.xml_path: page_split(p, root) for p in pages}
    if any(named.values()):  # folders called train/ val/ test/ decide the split
        page_splits: dict[str, list] = {}
        for p in pages:
            page_splits.setdefault(named[p.xml_path] or "train", []).append(p)
    else:
        page_splits = _random_split(pages, data_cfg)

    splits = {}
    for name, ps in page_splits.items():
        rows = [r for p in ps for r in page_to_rows(p, data_cfg)]
        if rows:
            splits[name] = Dataset.from_list(rows)
    unit = data_cfg.get("unit", "page")
    print(f"Read {len(pages)} pages. Examples ({unit}s): " + ", ".join(
        f"{k}={len(v)} from {len(page_splits[k])} pages" for k, v in splits.items()))
    return DatasetDict(splits)


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
DEFAULT_HTR_PROMPTS = {
    "page": "Transcribe all the text on this page, line by line. Keep the original spelling and abbreviations.",
    "region": "Transcribe the text in this image, line by line. Keep the original spelling and abbreviations.",
    "line": "Transcribe this line of text exactly as written.",
}


def default_prompt(cfg: dict) -> str | None:
    if cfg.get("prompt") is not None:  # "" means: image only, no text (as CHURRO-3B expects)
        return cfg["prompt"]
    if cfg.get("source") in ("xml", "alto", "page"):
        return DEFAULT_HTR_PROMPTS[cfg.get("unit", "page")]
    return None


class Formatter:
    """Turn one dataset row (CANONICAL columns) into ``{"images": [...], "messages": [...]}``."""

    image_col = "image"

    def __init__(self, data_cfg: dict):
        first = (data_cfg.get("sources") or [{}])[0]
        self.prompt = default_prompt({**data_cfg, **first})  # used for --images and rows without a prompt
        self.system_prompt = data_cfg.get("system_prompt")
        self.max_image_size = data_cfg.get("max_image_size")
        # CHURRO-DS answers are <HistoricalDocument> XML: train on plain text unless asked not to.
        self.churro_output = data_cfg.get("churro_output", "text")

    def image(self, row: dict) -> Image.Image:
        img = row[self.image_col]
        if isinstance(img, list):
            img = img[0]
        if isinstance(img, dict) and "path" in img:  # datasets Image(decode=False)
            img = io.BytesIO(img["bytes"]) if img.get("bytes") else img["path"]
        if isinstance(img, (str, Path, io.BytesIO)):
            img = Image.open(img)
        img = img.convert("RGB")
        if row.get("crop"):  # a region or line from ALTO / PAGE XML
            x0, y0, x1, y1 = row["crop"]
            if row.get("page_size"):  # the XML may describe a differently sized copy of the image
                sx, sy = img.width / row["page_size"][0], img.height / row["page_size"][1]
                x0, x1, y0, y1 = x0 * sx, x1 * sx, y0 * sy, y1 * sy
            else:
                sx = sy = 1.0
            box = (int(max(0, x0)), int(max(0, y0)), int(min(img.width, x1)), int(min(img.height, y1)))
            img = img.crop(box)
            if row.get("polygon"):  # white out neighbouring lines that fall inside the box
                pts = row["polygon"]
                outline = [(pts[i] * sx - box[0], pts[i + 1] * sy - box[1]) for i in range(0, len(pts) - 1, 2)]
                mask = Image.new("L", img.size, 0)
                ImageDraw.Draw(mask).polygon(outline, fill=255)
                img = Image.composite(img, Image.new("RGB", img.size, "white"), mask)
        if self.max_image_size and max(img.size) > self.max_image_size:
            img.thumbnail((self.max_image_size, self.max_image_size))
        return img

    def prompt_text(self, row: dict) -> str:
        prompt = row.get("prompt")
        if prompt is None:
            prompt = self.prompt
        if prompt is None:
            raise ValueError("No prompt: set data.prompt_column or a fixed data.prompt in your config.")
        return str(prompt)

    def response_text(self, row: dict) -> str:
        resp = row["response"]
        if isinstance(resp, list):  # e.g. ChartQA stores answers as a list
            resp = resp[0]
        resp = str(resp).strip()
        if self.churro_output == "text" and resp.startswith("<HistoricalDocument"):
            from churro import to_text

            resp = to_text(resp)
        return resp

    def prompt_messages(self, row: dict) -> list[dict]:
        """Everything up to (not including) the assistant's answer."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": self.system_prompt}]})
        content = [{"type": "image"}]
        if prompt := self.prompt_text(row):
            content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        return messages

    def __call__(self, row: dict) -> dict:
        messages = self.prompt_messages(row)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": self.response_text(row)}]})
        return {"images": [self.image(row)], "messages": messages}


# --------------------------------------------------------------------------- #
# Preview: python data.py configs/my.yaml
# --------------------------------------------------------------------------- #
def preview(config: str, examples: int = 3, out: str = "checks/preview") -> None:
    """Show what a config reads, before spending GPU time: examples per split, a few
    transcriptions, and images saved exactly as the model will see them (crop, mask, resize)."""
    import yaml

    data_cfg = yaml.safe_load(Path(config).read_text())["data"]
    splits = load_splits(data_cfg)
    print("\nExamples per split: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    formatter = Formatter(data_cfg)
    out_dir = Path(out) / Path(config).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    train = splits.get("train") or next(iter(splits.values()))
    for i in range(min(examples, len(train))):
        row = train[i]
        path = out_dir / f"train_{i}.jpg"
        formatter.image(row).convert("RGB").save(path, quality=90)
        prompt = formatter.prompt_text(row)
        text = formatter.response_text(row)
        print(f"\n--- train example {i}: {path}")
        print(f"prompt:   {prompt or '(image only)'}")
        print("response: " + (text[:400] + (" ..." if len(text) > 400 else "")).replace("\n", "\n          "))
    print(f"\nOpen the images in {out_dir}/ to check the crops (OnDemand's Files app shows them).")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        sys.exit("Usage: python data.py configs/my.yaml [number of examples]")
    preview(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
