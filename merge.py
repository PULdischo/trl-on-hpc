"""Merge a LoRA adapter into its base model so it loads like any other model (e.g. in vLLM).

    python merge.py outputs/chartqa_qwen2vl_7b/final merged/qwen2vl-7b-chartqa

The base model is loaded in bfloat16 (not quantized), so this needs enough CPU
or GPU memory for the full model. A 7B model needs about 16 GB.
"""

from __future__ import annotations

from pathlib import Path

import torch
import typer
import yaml
from peft import PeftConfig, PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from common import go_offline


def main(adapter: Path, output: Path):
    go_offline()
    base_name = PeftConfig.from_pretrained(str(adapter)).base_model_name_or_path
    trust = False
    if (adapter / "train_config.yaml").exists():
        trust = yaml.safe_load((adapter / "train_config.yaml").read_text())["model"].get("trust_remote_code", False)

    print(f"Loading base model {base_name}")
    base = AutoModelForImageTextToText.from_pretrained(
        base_name, dtype=torch.bfloat16, trust_remote_code=trust, use_kernels=False
    )
    model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    model.save_pretrained(output)
    AutoProcessor.from_pretrained(adapter, trust_remote_code=trust).save_pretrained(output)
    print(f"Merged model saved to {output}")


if __name__ == "__main__":
    typer.run(main)
