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
import time
import unicodedata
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


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).lower()).strip()


def nls(pred: str, ref: str) -> float:
    """Normalized Levenshtein similarity, as reported for CHURRO (approximately: their text
    normalization has a few more steps). 1 = identical; case and spacing are ignored."""
    p, r = _norm(pred), _norm(ref)
    if not p and not r:
        return 1.0
    return 1 - _distance(p, r) / max(len(p), len(r))


def cer(pred: str, ref: str) -> float:
    """Character error rate: edit distance / reference length (common for OCR / HTR)."""
    return _distance(pred, ref) / max(len(ref), 1)


def _distance(pred: str, ref: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein

        return Levenshtein.distance(pred, ref)
    except ImportError:
        prev = list(range(len(ref) + 1))
        for i, pc in enumerate(pred, 1):
            cur = [i]
            for j, rc in enumerate(ref, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (pc != rc)))
            prev = cur
        return prev[-1]


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def generate(model, processor, formatter: Formatter, rows: list[dict], max_new_tokens: int,
             gen_kwargs: dict | None = None) -> list[str]:
    prompts = [formatter.prompt_messages(r) for r in rows]
    texts = [processor.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    images = [[formatter.image(r)] for r in rows]
    inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **(gen_kwargs or {}))
    out = out[:, inputs["input_ids"].shape[1]:]
    pad = processor.tokenizer.pad_token_id
    n_tokens = [int((o != pad).sum()) for o in out]
    return [t.strip() for t in processor.batch_decode(out, skip_special_tokens=True)], n_tokens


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
    # Extra decoding settings, e.g. {repetition_penalty: 1.2} or {no_repeat_ngram_size: 30} against loops.
    gen_kwargs = pred_cfg.get("generate", {})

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

    from churro import to_text  # CHURRO-style XML answers are scored as plain text

    scores = {"exact_match": [], "relaxed_match": [], "cer": [], "nls": []}
    ref_chars, runaway, started = [], 0, time.time()
    with out.open("w") as f:
        for i in tqdm(range(0, len(rows), batch_size), desc="Generating"):
            batch = rows[i:i + batch_size]
            preds, n_tokens = generate(model, processor, formatter, batch, max_new_tokens, gen_kwargs)
            runaway += sum(n >= max_new_tokens for n in n_tokens)
            for j, (row, pred) in enumerate(zip(batch, preds)):
                record = {"index": i + j, "prediction": pred, "tokens": n_tokens[j]}
                if images is not None:
                    img_path = Path(row[formatter.image_col])
                    record["image"] = str(img_path)
                    img_path.with_suffix(".md").write_text(pred + "\n")
                else:
                    ref = to_text(formatter.response_text(row))
                    pred = to_text(pred)
                    record.update(prompt=formatter.prompt_text(row), reference=ref)
                    record["exact_match"] = exact_match(pred, ref)
                    record["relaxed_match"] = relaxed_match(pred, ref)
                    record["cer"] = cer(pred, ref)
                    record["nls"] = nls(pred, ref)
                    for k in scores:
                        scores[k].append(record[k])
                    ref_chars.append(max(len(ref), 1))
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(rows)} predictions to {out}")
    if images is not None:
        print(f"Also wrote one .md file next to each image in {images}")
    elif rows:
        print(f"Model: {cfg['model']['name']}  adapter: {adapter or 'none (base model)'}  split: {split}")
        for k in ("exact_match", "relaxed_match"):
            print(f"  {k:14s} {sum(scores[k]) / len(scores[k]):.4f}")
        # Like HTR tools (e.g. Kraken): all character errors / all reference characters,
        # so one runaway answer on a short line can't dominate the score.
        errors = sum(c * n for c, n in zip(scores["cer"], ref_chars))
        summary = {
            "config": str(config), "model": cfg["model"]["name"], "adapter": str(adapter) if adapter else None,
            "split": split, "examples": len(rows), "max_new_tokens": max_new_tokens, "generate": gen_kwargs,
            "cer": errors / sum(ref_chars), "cer_median": sorted(scores["cer"])[len(rows) // 2],
            "nls": sum(scores["nls"]) / len(rows), "exact_match": sum(scores["exact_match"]) / len(rows),
            "relaxed_match": sum(scores["relaxed_match"]) / len(rows),
            "hit_max_new_tokens": runaway, "seconds": round(time.time() - started, 1),
            "seconds_per_example": round((time.time() - started) / len(rows), 2),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }  # fmt: skip
        out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"  {'cer':14s} {summary['cer']:.4f}   (median per example: {summary['cer_median']:.4f})")
        print(f"  {'nls':14s} {summary['nls']:.4f}   (CHURRO's similarity score, approximately; higher is better)")
        if runaway:
            print(f"  {runaway} answer(s) hit max_new_tokens={max_new_tokens} (often a repetition loop).")
        print(f"  {summary['seconds_per_example']} s per example. Summary: {out.with_suffix('.summary.json')}")


if __name__ == "__main__":
    typer.run(main)
