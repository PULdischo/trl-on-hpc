"""Shared helpers: config loading, model loading and the training collator."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from data import Formatter


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for section in ("model", "data"):
        if section not in cfg:
            raise ValueError(f"Config {path} is missing the '{section}:' section")
    return cfg


def go_offline() -> None:
    """Compute nodes have no internet: make Hugging Face use the local cache only.

    Run ``python fetch.py model ...`` / ``python fetch.py dataset ...`` on the
    login node first so everything is in the cache.
    """
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def quantization_config(kind: str | None) -> BitsAndBytesConfig | None:
    if kind in (None, "none", False):
        return None
    if kind == "4bit":  # QLoRA, as in the TRL cookbook
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    if kind == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    raise ValueError(f"model.quantization must be none, 4bit or 8bit, got {kind!r}")


def load_model_and_processor(model_cfg: dict, quantization: str | None = None, for_training: bool = True):
    """Load any Hugging Face image-text-to-text model (Qwen-VL, Gemma 3, SmolVLM, LLaVA, ...)."""
    from accelerate import PartialState

    name = model_cfg["name"]
    quant = quantization_config(quantization if quantization is not None else model_cfg.get("quantization"))

    kwargs = dict(
        dtype=torch.bfloat16,
        attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
        trust_remote_code=model_cfg.get("trust_remote_code", False),
        # transformers 5 fetches optimized "hub kernels" from the internet by default,
        # which fails on offline compute nodes. They add little for LoRA, so default off.
        use_kernels=model_cfg.get("use_kernels", False),
    )
    if quant is not None:
        kwargs["quantization_config"] = quant
        # With several GPUs (one process per GPU), each process keeps a full copy on its own GPU.
        kwargs["device_map"] = {"": PartialState().local_process_index}
    elif not for_training:
        kwargs["device_map"] = "auto"

    model = AutoModelForImageTextToText.from_pretrained(name, **kwargs)

    proc_kwargs = {"trust_remote_code": kwargs["trust_remote_code"]}
    for key in ("min_pixels", "max_pixels"):  # Qwen-VL image resolution knobs
        if model_cfg.get(key):
            proc_kwargs[key] = model_cfg[key]
    processor = AutoProcessor.from_pretrained(name, **proc_kwargs)
    return model, processor


def _image_token_ids(processor) -> list[int]:
    tok = processor.tokenizer
    ids = set()
    for attr in ("image_token", "boi_token", "eoi_token", "vision_start_token", "vision_end_token"):
        token = getattr(processor, attr, None) or getattr(tok, attr, None)
        if isinstance(token, str):
            tid = tok.convert_tokens_to_ids(token)
            if tid is not None and tid != tok.unk_token_id:
                ids.add(tid)
    for attr in ("image_token_id", "image_token_index"):
        tid = getattr(processor, attr, None)
        if isinstance(tid, int):
            ids.add(tid)
    return sorted(ids)


class VLMCollator:
    """Turn a list of raw rows into a padded training batch.

    This works the same way as the ``collate_fn`` in the TRL cookbook, with one
    change: by default the loss is computed only on the assistant's answer.
    The system prompt, user prompt and image tokens are not trained on.
    """

    def __init__(self, processor, formatter: Formatter, train_on_prompt: bool = False, sources: dict | None = None):
        self.processor = processor
        self.sources = sources or {}  # split name -> MixedRows, for rows that are only references
        self.formatter = formatter
        self.train_on_prompt = train_on_prompt
        self.processor.tokenizer.padding_side = "right"
        self.image_token_ids = _image_token_ids(processor)

    def _encode(self, conversations, images, add_generation_prompt=False):
        texts = [
            self.processor.apply_chat_template(c, tokenize=False, add_generation_prompt=add_generation_prompt)
            for c in conversations
        ]
        return self.processor(text=texts, images=images, return_tensors="pt", padding=True)

    def __call__(self, rows):
        rows = [self.sources[r["_split"]][r["_ref"]] if "_ref" in r else r for r in rows]
        examples = [self.formatter(r) for r in rows]
        images = [ex["images"] for ex in examples]
        batch = self._encode([ex["messages"] for ex in examples], images)

        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        if self.train_on_prompt:
            for tid in self.image_token_ids:
                labels[labels == tid] = -100
        else:
            prompts = self._encode([ex["messages"][:-1] for ex in examples], images, add_generation_prompt=True)
            for i, n in enumerate(prompts["attention_mask"].sum(dim=1).tolist()):
                labels[i, :n] = -100
        batch["labels"] = labels
        return batch
