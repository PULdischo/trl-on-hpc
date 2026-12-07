"""Fine-tune a vision-language model with LoRA / QLoRA using TRL's SFTTrainer.

    python train.py configs/chartqa_qwen2vl_7b.yaml

Run this on a GPU compute node (see train.slurm). It does not need internet as
long as you ran ``python fetch.py model ...`` and ``python fetch.py dataset ...``
on the login node first.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import typer
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from common import VLMCollator, go_offline, load_config, load_model_and_processor
from data import Formatter, load_splits


def main(
    config: Path = typer.Argument(..., help="YAML config, e.g. configs/chartqa_qwen2vl_7b.yaml"),
    resume: bool = typer.Option(False, help="Resume from the last checkpoint in output_dir"),
):
    go_offline()
    cfg = load_config(config)
    train_cfg = dict(cfg.get("training", {}))
    output_dir = Path(train_cfg.setdefault("output_dir", f"outputs/{config.stem}"))

    # ---- data ------------------------------------------------------------
    splits = load_splits(cfg["data"])
    if "train" not in splits:
        raise ValueError("No training split found. Check data.train_split (hub) or data.path (folder).")
    formatter = Formatter(cfg["data"])
    print(f"Train examples: {len(splits['train'])}", end="")
    print(f"  |  eval examples: {len(splits['eval'])}" if "eval" in splits else "")
    print("Example conversation:", formatter(splits["train"][0])["messages"])

    # ---- model -----------------------------------------------------------
    model, processor = load_model_and_processor(cfg["model"])

    lora_cfg = cfg.get("lora")
    peft_config = None
    if lora_cfg:  # leave out the `lora:` section for full fine-tuning
        peft_config = LoraConfig(
            r=lora_cfg.get("r", 8),
            lora_alpha=lora_cfg.get("alpha", 16),
            lora_dropout=lora_cfg.get("dropout", 0.05),
            target_modules=lora_cfg.get("target_modules", "all-linear"),
            bias="none",
            task_type="CAUSAL_LM",
        )

    # ---- trainer ---------------------------------------------------------
    if "eval" not in splits:
        train_cfg["eval_strategy"] = "no"
        train_cfg["load_best_model_at_end"] = False
    train_cfg.setdefault("report_to", "none")
    train_cfg.setdefault("bf16", True)
    train_cfg.setdefault("activation_checkpointing", True)  # saves GPU memory
    train_cfg.setdefault("activation_checkpointing_kwargs", {"use_reentrant": False})
    # We format and tokenize in the collator, so TRL must pass the raw rows through.
    train_cfg["remove_unused_columns"] = False
    train_cfg["dataset_kwargs"] = {"skip_prepare_dataset": True}

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**train_cfg),
        train_dataset=splits["train"],
        eval_dataset=splits.get("eval"),
        data_collator=VLMCollator(processor, formatter, cfg.get("train_on_prompt", False)),
        processing_class=processor,
        peft_config=peft_config,
    )
    if peft_config is not None and trainer.accelerator.is_main_process:
        trainer.model.print_trainable_parameters()

    trainer.train(resume_from_checkpoint=resume or None)

    # ---- save ------------------------------------------------------------
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    if trainer.accelerator.is_main_process:
        processor.save_pretrained(final_dir)
        shutil.copy(config, final_dir / "train_config.yaml")
        print(f"\nSaved {'LoRA adapter' if peft_config else 'model'} to {final_dir}")
        print(f"Next: python predict.py {config} --adapter {final_dir}")


if __name__ == "__main__":
    typer.run(main)
