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

from common import VLMCollator, go_offline, load_config, load_model_and_processor, lora_targets
from data import Formatter, MixedRows, load_splits
from manifest import model_card_section, write_manifest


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

    # ---- training settings (checked before the slow model load) ----------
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

    try:
        args = SFTConfig(**train_cfg)
    except TypeError as e:
        raise SystemExit(f"Problem in the `training:` section of {config}: {e}\n"
                         "See https://huggingface.co/docs/trl/sft_trainer#trl.SFTConfig for valid options.")

    # ---- record the training data (references only) ----------------------
    summary = write_manifest(splits, cfg["data"], output_dir)
    print(f"Wrote {output_dir}/training_data.json(l): " + "; ".join(
        f"{s.get('repo') or s.get('path')}: {s['examples']}" for s in summary["sources"]))

    # ---- model -----------------------------------------------------------
    model, processor = load_model_and_processor(cfg["model"])

    lora_cfg = cfg.get("lora")
    peft_config = None
    if lora_cfg:  # leave out the `lora:` section for full fine-tuning
        peft_config = LoraConfig(
            r=lora_cfg.get("r", 8),
            lora_alpha=lora_cfg.get("alpha", 16),
            lora_dropout=lora_cfg.get("dropout", 0.05),
            target_modules=lora_targets(lora_cfg.get("target_modules", "all-linear")),
            bias="none",
            task_type="CAUSAL_LM",
        )

    # ---- trainer ---------------------------------------------------------
    # Combined sources (MixedRows) are passed to TRL as row numbers; the collator fetches the rows.
    mixed = {k: v for k, v in splits.items() if isinstance(v, MixedRows)}
    train_ds = mixed["train"].for_trainer("train") if "train" in mixed else splits["train"]
    eval_ds = mixed["eval"].for_trainer("eval") if "eval" in mixed else splits.get("eval")

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=VLMCollator(processor, formatter, cfg.get("train_on_prompt", False), sources=mixed),
        processing_class=processor,
        peft_config=peft_config,
    )
    if peft_config is not None and trainer.accelerator.is_main_process:
        trainer.model.print_trainable_parameters()

    result = trainer.train(resume_from_checkpoint=resume or None)

    # ---- save ------------------------------------------------------------
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    if trainer.accelerator.is_main_process:
        processor.save_pretrained(final_dir)
        shutil.copy(config, final_dir / "train_config.yaml")
        for name in ("training_data.json", "training_data.jsonl"):
            shutil.copy(output_dir / name, final_dir / name)
        import json

        import torch

        stats = {
            "train_examples": len(splits["train"]), "steps": result.global_step,
            "epochs": train_cfg.get("num_train_epochs"), "seconds": round(result.metrics["train_runtime"], 1),
            "train_loss": result.metrics.get("train_loss"), "gpus": max(torch.cuda.device_count(), 1),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if torch.cuda.is_available() else None,
        }  # fmt: skip
        (final_dir / "train_results.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(f"Training: {stats['seconds'] / 60:.1f} min on {stats['gpus']}x {stats['gpu']}, "
              f"peak memory {stats['peak_gpu_memory_gb']} GB")
        card = final_dir / "README.md"
        card.write_text((card.read_text() if card.exists() else "") + model_card_section(summary))
        print(f"\nSaved {'LoRA adapter' if peft_config else 'model'} to {final_dir}")
        print(f"Next: python predict.py {config} --adapter {final_dir}")


if __name__ == "__main__":
    typer.run(main)
