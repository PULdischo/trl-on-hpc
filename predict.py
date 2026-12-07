"""Run a base or fine-tuned model on the test split (with scores) or on a folder of new images.

    # Score the base model, before fine-tuning
    python predict.py configs/chartqa_qwen2vl_7b.yaml --no-adapter

    # Score the fine-tuned model
    python predict.py configs/chartqa_qwen2vl_7b.yaml --adapter outputs/chartqa_qwen2vl_7b/final

    # Transcribe new images with the fine-tuned model (writes one .md per image)
    python predict.py configs/htr_folder_example.yaml --adapter outputs/htr/final --images new_img/

Results go to ``predictions/<name>.jsonl``, with a short summary printed at the end.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import typer
from tqdm import tqdm

from common import go_offline, load_config, load_model_and_processor
from data import IMAGE_EXTENSIONS, Formatter, load_splits


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower().rstrip("."))


def exact_match(pred: str, ref: str) -> float:
    return float(_normalize(pred) == _normalize(ref))


def relaxed_match(pred: str, ref: str, tolerance: float = 0.05) -> float:
    """ChartQA-style accuracy: numbers may be off by 5%, everything else must match exactly."""
    try:
        p, r = float(pred.strip().rstrip("%").replace(",", "")), float(ref.strip().rstrip("%").replace(",", ""))
        return float(abs(p - r) <= tolerance * abs(r)) if r != 0 else float(p == r)
    except ValueError:
        return exact_match(pred, ref)


def cer(pred: str, ref: str) -> float:
    """Character error rate: edit distance / reference length (common for OCR / HTR)."""
    try:
        from rapidfuzz.distance import Levenshtein

        dist = Levenshtein.distance(pred, ref)
    except ImportError:
        prev = list(range(len(ref) + 1))
        for i, pc in enumerate(pred, 1):
            cur = [i]
            for j, rc in enumerate(ref, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (pc != rc)))
            prev = cur
        dist = prev[-1]
    return dist / max(len(ref), 1)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def generate(model, processor, formatter: Formatter, rows: list[dict], max_new_tokens: int) -> list[str]:
    prompts = [formatter.prompt_messages(r) for r in rows]
    texts = [processor.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    images = [[formatter.image(r)] for r in rows]
    inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    out = out[:, inputs["input_ids"].shape[1]:]
    return [t.strip() for t in processor.batch_decode(out, skip_special_tokens=True)]


def main(
    config: Path = typer.Argument(..., help="The same YAML config you trained with"),
    adapter: Path = typer.Option(None, help="Folder with the trained LoRA adapter (outputs/<name>/final)"),
    no_adapter: bool = typer.Option(False, "--no-adapter", help="Score the base model, without fine-tuning"),
    images: Path = typer.Option(None, help="Run on this folder of new images instead of the test split"),
    split: str = typer.Option("test", help="Which split to score: test or eval"),
    limit: int = typer.Option(None, help="Only use the first N examples"),
    batch_size: int = typer.Option(8),
    max_new_tokens: int = typer.Option(None, help="Defaults to predict.max_new_tokens in the config, or 512"),
    out: Path = typer.Option(None, help="Output .jsonl (default: predictions/<run>.jsonl)"),
):
    if adapter is None and not no_adapter:
        raise typer.BadParameter("Pass --adapter <folder>, or --no-adapter to score the base model")
    go_offline()
    cfg = load_config(config)
    pred_cfg = cfg.get("predict", {})
    max_new_tokens = max_new_tokens or pred_cfg.get("max_new_tokens", 512)

    model, processor = load_model_and_processor(
        cfg["model"], quantization=pred_cfg.get("quantization", cfg["model"].get("quantization")), for_training=False
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    processor.tokenizer.padding_side = "left"  # required for batched generation
    formatter = Formatter(cfg["data"])

    if images is not None:
        paths = sorted(p for p in images.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        rows = [{formatter.image_col: str(p)} for p in paths]
    else:
        splits = load_splits(cfg["data"])
        if split not in splits:
            raise typer.BadParameter(f"No '{split}' split. Available: {list(splits)}")
        rows = list(splits[split])
    if limit:
        rows = rows[:limit]

    run = "base" if adapter is None else adapter.parent.name
    out = out or Path("predictions") / f"{config.stem}__{run}__{'images' if images else split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    scores = {"exact_match": [], "relaxed_match": [], "cer": []}
    with out.open("w") as f:
        for i in tqdm(range(0, len(rows), batch_size), desc="Generating"):
            batch = rows[i:i + batch_size]
            for j, (row, pred) in enumerate(zip(batch, generate(model, processor, formatter, batch, max_new_tokens))):
                record = {"index": i + j, "prediction": pred}
                if images is not None:
                    img_path = Path(row[formatter.image_col])
                    record["image"] = str(img_path)
                    img_path.with_suffix(".md").write_text(pred + "\n")
                else:
                    ref = formatter.response_text(row)
                    record.update(prompt=formatter.prompt_text(row), reference=ref)
                    record["exact_match"] = exact_match(pred, ref)
                    record["relaxed_match"] = relaxed_match(pred, ref)
                    record["cer"] = cer(pred, ref)
                    for k in scores:
                        scores[k].append(record[k])
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(rows)} predictions to {out}")
    if images is not None:
        print(f"Also wrote one .md file next to each image in {images}")
    elif rows:
        print(f"Model: {cfg['model']['name']}  adapter: {adapter or 'none (base model)'}  split: {split}")
        for k, v in scores.items():
            print(f"  {k:14s} {sum(v) / len(v):.4f}")


if __name__ == "__main__":
    typer.run(main)
