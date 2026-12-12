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


# LoRA target presets: regexes that work across Qwen2.5-VL, Qwen3-VL, Qwen3.5+/Qwen4 (incl. linear-attention
# and MoE shared-expert layers). Use one in a config as `lora: {target_modules: preset:language+vision}` (the default in configs/).
# - language:   every attention / linear-attention / MLP projection of the language model
# - vision_mlp: the MLP layers of the vision tower (all the old q/k/v/o/gate/up/down list reached there)
# - vision:     attention + MLP of the vision tower
# Fused MoE expert weights (3-D parameters) are not nn.Linear layers, so no preset reaches them.
LORA_PRESETS = {
    "language": r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj"
                r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(shared_expert\.)?(gate|up|down)_proj)",
    "vision_mlp": r".*visual\.blocks\.\d+\.mlp\.(gate_proj|up_proj|down_proj|linear_fc1|linear_fc2)",
    "vision": r".*visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(gate_proj|up_proj|down_proj|linear_fc1|linear_fc2))",
    # the vision-language projector: Qwen3-VL merger + deepstack mergers, Qwen2.5-VL merger.mlp.0/2
    "merger": r".*visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2|mlp\.(0|2))",
}


def lora_targets(value):
    """Resolve `preset:a+b` to one regex; pass anything else (a list, a regex, "all-linear") through."""
    if isinstance(value, str) and value.startswith("preset:"):
        names = value.removeprefix("preset:").split("+")
        unknown = [n for n in names if n not in LORA_PRESETS]
        if unknown:
            raise ValueError(f"Unknown LoRA preset(s) {unknown}; choose from {sorted(LORA_PRESETS)}")
        return "|".join(f"(?:{LORA_PRESETS[n]})" for n in names)
    return value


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
        if model_cfg.get("max_memory_per_gpu"):  # e.g. "60GiB": split a large model evenly, leaving room to generate
            kwargs["max_memory"] = {i: model_cfg["max_memory_per_gpu"] for i in range(torch.cuda.device_count())}

    model = AutoModelForImageTextToText.from_pretrained(name, **kwargs)

    proc_kwargs = {"trust_remote_code": kwargs["trust_remote_code"]}
    for key in ("min_pixels", "max_pixels"):  # Qwen-VL image resolution knobs
        if model_cfg.get(key):
            proc_kwargs[key] = model_cfg[key]
    if model_cfg.get("tokenizer_subfolder"):
        processor = _processor_from_subfolder(name, model_cfg["tokenizer_subfolder"], proc_kwargs)
    else:
        processor = AutoProcessor.from_pretrained(name, **proc_kwargs)
    # Extra chat-template options, e.g. {enable_thinking: false} for Qwen3.5+ models that would
    # otherwise "think" before transcribing. Used by render_chat in training and prediction.
    processor.chat_template_kwargs = dict(model_cfg.get("chat_template_kwargs") or {})
    return model, processor


def _processor_from_subfolder(name: str, subfolder: str, proc_kwargs: dict):
    """Build the built-in transformers processor with the tokenizer + chat template from a subfolder.

    For repos whose default processor is custom code (e.g. Qwen/Qwen4-35B-A3B ships a Python chat
    encoder and a plain Hugging Face version in tokenizer-compat/), this avoids trust_remote_code.
    """
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, PreTrainedTokenizerFast
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES

    root = Path(name) if Path(name).is_dir() else Path(snapshot_download(name, local_files_only=True))
    sub = root / subfolder
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(sub))
    template = (sub / "chat_template.jinja").read_text() if (sub / "chat_template.jinja").exists() else None
    model_type = AutoConfig.from_pretrained(name).model_type
    cls = getattr(transformers, PROCESSOR_MAPPING_NAMES[model_type])
    proc_kwargs = {k: v for k, v in proc_kwargs.items() if k != "trust_remote_code"}
    return cls.from_pretrained(str(root), tokenizer=tokenizer, chat_template=template or tokenizer.chat_template,
                               **proc_kwargs)


def render_chat(processor, messages: list[dict], add_generation_prompt: bool = False) -> str:
    """apply_chat_template with the config's chat_template_kwargs."""
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                         **getattr(processor, "chat_template_kwargs", {}))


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
        texts = [render_chat(self.processor, c, add_generation_prompt) for c in conversations]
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
