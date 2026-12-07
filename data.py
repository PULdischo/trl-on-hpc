"""Load training data and turn each row into a chat-formatted example.

Two kinds of data source are supported (set `data.source` in your config):

* ``hub``    – a dataset on the Hugging Face Hub (download it first on the
               login node with ``python fetch.py dataset <repo>``).
* ``folder`` – a local folder of images. Responses come either from a
               ``metadata.jsonl`` file or from a text file with the same name
               as each image (``0001.jpg`` + ``0001.md``). That second layout
               is exactly what https://github.com/PULdischo/vlms-on-hpc writes,
               so you can correct its OCR output and fine-tune on it.

Every row ends up as::

    {"images": [PIL.Image], "messages": [system?, user(image + prompt), assistant(response)]}
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from PIL import Image, ImageFile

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
def load_splits(data_cfg: dict) -> DatasetDict:
    """Return a DatasetDict with any of the keys ``train``, ``eval``, ``test``."""
    source = data_cfg.get("source", "hub")
    if source == "hub":
        splits = _load_hub(data_cfg)
    elif source == "folder":
        splits = _load_folder(data_cfg)
    else:
        raise ValueError(f"data.source must be 'hub' or 'folder', got {source!r}")

    for name, key in (("train", "max_train_samples"), ("eval", "max_eval_samples"), ("test", "max_test_samples")):
        limit = data_cfg.get(key)
        if name in splits and limit:
            splits[name] = splits[name].select(range(min(limit, len(splits[name]))))
    return splits


def _load_hub(data_cfg: dict) -> DatasetDict:
    splits = {}
    for name in ("train", "eval", "test"):
        split = data_cfg.get(f"{name}_split")
        if split:
            splits[name] = load_dataset(data_cfg["name"], data_cfg.get("config"), split=split)
    return DatasetDict(splits)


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

    random.Random(data_cfg.get("seed", 42)).shuffle(rows)
    n_eval = int(len(rows) * data_cfg.get("eval_fraction", 0.1))
    n_test = int(len(rows) * data_cfg.get("test_fraction", 0.1))
    splits = {"train": rows[n_eval + n_test:]}
    if n_eval:
        splits["eval"] = rows[:n_eval]
    if n_test:
        splits["test"] = rows[n_eval:n_eval + n_test]
    print(f"Split {len(rows)} pairs into " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    return DatasetDict({k: Dataset.from_list(v) for k, v in splits.items()})


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
class Formatter:
    """Turn one raw dataset row into ``{"images": [...], "messages": [...]}``."""

    def __init__(self, data_cfg: dict):
        source = data_cfg.get("source", "hub")
        default_cols = ("image", "prompt", "response")
        self.image_col = data_cfg.get("image_column", default_cols[0])
        self.prompt_col = data_cfg.get("prompt_column", default_cols[1] if source == "folder" else None)
        self.response_col = data_cfg.get("response_column", default_cols[2])
        self.prompt = data_cfg.get("prompt")
        self.system_prompt = data_cfg.get("system_prompt")
        self.max_image_size = data_cfg.get("max_image_size")

    def image(self, row: dict) -> Image.Image:
        img = row[self.image_col]
        if isinstance(img, list):
            img = img[0]
        if isinstance(img, dict) and "path" in img:  # datasets Image(decode=False)
            img = img.get("bytes") or img["path"]
        if isinstance(img, (str, Path)):
            img = Image.open(img)
        img = img.convert("RGB")
        if self.max_image_size and max(img.size) > self.max_image_size:
            img.thumbnail((self.max_image_size, self.max_image_size))
        return img

    def prompt_text(self, row: dict) -> str:
        if self.prompt_col and row.get(self.prompt_col):
            return str(row[self.prompt_col])
        if self.prompt:
            return self.prompt
        raise ValueError("No prompt: set data.prompt_column or a fixed data.prompt in your config.")

    def response_text(self, row: dict) -> str:
        resp = row[self.response_col]
        if isinstance(resp, list):  # e.g. ChartQA stores answers as a list
            resp = resp[0]
        return str(resp).strip()

    def prompt_messages(self, row: dict) -> list[dict]:
        """Everything up to (not including) the assistant's answer."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": self.system_prompt}]})
        messages.append(
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": self.prompt_text(row)}],
            }
        )
        return messages

    def __call__(self, row: dict) -> dict:
        messages = self.prompt_messages(row)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": self.response_text(row)}]})
        return {"images": [self.image(row)], "messages": messages}
