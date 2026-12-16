"""Run a base or fine-tuned model on the test split (with scores) or on a folder of new images.

    # Score the base model, before fine-tuning
    python predict.py configs/chartqa_qwen2vl_7b.yaml --no-adapter

    # Score the fine-tuned model
    python predict.py configs/chartqa_qwen2vl_7b.yaml --adapter outputs/chartqa_qwen2vl_7b/final

    # Transcribe new images with the fine-tuned model (writes one .md per image)
    python predict.py configs/htr_folder_example.yaml --adapter outputs/htr/final --images new_img/

    # Transcribe every line of pages segmented in eScriptorium (ALTO or PAGE XML + images), and
    # write copies of the XML with the text filled in, ready to import back (line-level models)
    python predict.py configs/letters.yaml --adapter outputs/letters/final --xml data/new_pages --xml-out data/new_pages_htr

    # A large folder, split over a Slurm job array: this job takes every 8th file, from the 3rd,
    # and skips files already done by an earlier, interrupted run
    python predict.py ... --images scans/ --shard 3/8 --skip-done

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

from common import go_offline, load_config, load_model_and_processor, render_chat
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


def cer(pred: str, ref: str, unicode_form: str | None = None) -> float:
    """Character error rate: edit distance / reference length (common for OCR / HTR).

    unicode_form (NFC, NFD, NFKC or NFKD) first brings both texts to the same Unicode form, so
    that "é" typed as one character and as e + a combining accent count as the same. This
    matters for transcriptions with diacritics, and most for stacked ones.
    """
    if unicode_form:
        pred, ref = unicodedata.normalize(unicode_form, pred), unicodedata.normalize(unicode_form, ref)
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


def looks_like_loop(text: str, tail: int = 500, ratio: float = 0.3, n_tokens: int | None = None) -> bool:
    """True if the end of an answer is highly repetitive (compresses to < 30% with zlib), or, given
    the number of tokens generated, if the visible text is far too short for them (under one
    character per two tokens): the model ended in a run of spaces or other whitespace, which
    is stripped from the answer and so cannot be seen in it.

    Use it on answers that hit max_new_tokens to tell a repetition loop (retry, change decoding
    or the model) from a long page that was cut off (raise max_new_tokens). Check from
    https://danielvanstrien.xyz/posts/2026/ocr-loop-checks/
    """
    import zlib

    if n_tokens is not None and len(text) < n_tokens / 2:
        return True
    end = text[-tail:].encode()
    return len(end) >= 100 and len(zlib.compress(end, 9)) / len(end) < ratio


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def generate(model, processor, formatter: Formatter, rows: list[dict], max_new_tokens: int,
             gen_kwargs: dict | None = None) -> list[str]:
    prompts = [formatter.prompt_messages(r) for r in rows]
    texts = [render_chat(processor, p, add_generation_prompt=True) for p in prompts]
    images = [[formatter.image(r)] for r in rows]
    inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **(gen_kwargs or {}))
    out = out[:, inputs["input_ids"].shape[1]:]
    pad = processor.tokenizer.pad_token_id
    n_tokens = [int((o != pad).sum()) for o in out]
    texts = processor.batch_decode(out, skip_special_tokens=True)
    # Models that "think" (Qwen3.5+) may still open with a reasoning block: keep only the answer.
    texts = [re.sub(r"^\s*<think>.*?</think>", "", t, count=1, flags=re.S) for t in texts]
    return [t.strip() for t in texts], n_tokens


def _parse_shard(shard: str | None) -> tuple[int, int]:
    if not shard:
        return 1, 1
    try:
        i, n = (int(x) for x in shard.split("/"))
        assert 1 <= i <= n
    except (ValueError, AssertionError):
        raise typer.BadParameter(f"--shard must be I/N with 1 <= I <= N, e.g. 3/8; got {shard!r}") from None
    return i, n


def _generate_with_retry(model, processor, formatter, batch, max_new_tokens, gen_kwargs, retry_kwargs):
    """Generate; answers that hit the token limit in a loop are generated again with retry_kwargs."""
    preds, n_tokens = generate(model, processor, formatter, batch, max_new_tokens, gen_kwargs)
    looped = [j for j, (p, n) in enumerate(zip(preds, n_tokens)) if n >= max_new_tokens and looks_like_loop(p, n_tokens=n)]
    if retry_kwargs and looped:
        again, again_n = generate(model, processor, formatter, [batch[j] for j in looped], max_new_tokens,
                                  gen_kwargs | retry_kwargs)  # fmt: skip
        for j, p, n in zip(looped, again, again_n):
            preds[j], n_tokens[j] = p, n
    return preds, n_tokens, (looped if retry_kwargs else [])


def transcribe_xml(model, processor, formatter, data_cfg, xml_dir: Path, out_dir: Path, out: Path, batch_size: int,
                   max_new_tokens: int, gen_kwargs: dict, retry_kwargs: dict | None, shard_i: int, shard_n: int,
                   skip_done: bool) -> None:  # fmt: skip
    """Transcribe every line of every ALTO/PAGE page under xml_dir; write each page's XML, with the
    text filled in, to the same relative path under out_dir. Pages are written as they finish, so
    an interrupted job can be resumed with --skip-done."""
    from htr_xml import find_pages, line_row, save_page, set_line_text

    if data_cfg.get("unit", "page") != "line":
        raise typer.BadParameter("--xml needs a line-level model (data.unit: line in the config)")
    cfg = {**data_cfg, "path": str(xml_dir), "image_path": None, "sources": None}
    include, exclude = data_cfg.get("include_types"), data_cfg.get("exclude_types")
    pages = find_pages(cfg)[shard_i - 1 :: shard_n]
    target = {p.xml_path: out_dir / p.xml_path.relative_to(xml_dir) for p in pages}
    if skip_done:
        before = len(pages)
        pages = [p for p in pages if not target[p.xml_path].exists()]
        print(f"Skipping {before - len(pages)} page(s) already in {out_dir}")
    out.parent.mkdir(parents=True, exist_ok=True)
    n_lines = runaway = 0
    started = time.time()
    with out.open("a" if skip_done else "w") as f:
        for page in tqdm(pages, desc="Pages"):
            from htr_xml import _keep_region

            lines = [ln for r in page.regions if _keep_region(r, include, exclude) for ln in r.lines if ln.bbox]
            rows = [line_row(page, ln, data_cfg) for ln in lines]
            for i in range(0, len(rows), batch_size):
                preds, n_tokens, retried = _generate_with_retry(model, processor, formatter, rows[i:i + batch_size],
                                                                max_new_tokens, gen_kwargs, retry_kwargs)  # fmt: skip
                for j, (ln, pred) in enumerate(zip(lines[i:i + batch_size], preds)):
                    set_line_text(ln, pred)
                    capped = n_tokens[j] >= max_new_tokens
                    runaway += capped
                    f.write(json.dumps({"xml": str(page.xml_path), "line": i + j, "prediction": pred,
                                        "tokens": n_tokens[j], "retried": j in retried, "hit_max_new_tokens": capped},
                                       ensure_ascii=False) + "\n")  # fmt: skip
                f.flush()
            save_page(page, target[page.xml_path])
            n_lines += len(lines)
    print(f"\nTranscribed {n_lines} lines on {len(pages)} pages in {time.time() - started:.0f} s; wrote XML to {out_dir}")
    if runaway:
        print(f"  {runaway} line(s) hit max_new_tokens={max_new_tokens}: check them, or raise max_new_tokens.")
    print(f"  Line-by-line output: {out}")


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
    xml: Path = typer.Option(None, help="Transcribe every line of the ALTO/PAGE XML pages in this folder "
                             "(line-level models), and write copies of the XML with the text filled in"),
    xml_out: Path = typer.Option(None, help="Where --xml writes the transcribed XML (default: <xml>_transcribed)"),
    shard: str = typer.Option(None, help="I/N: take every Nth image or page, starting at the Ith (1-based); "
                              "for Slurm job arrays"),
    skip_done: bool = typer.Option(False, help="With --images or --xml: skip files that already have output"),
    verify: bool = typer.Option(False, help="Afterwards, check each transcription against its page image "
                                "with ocr-decision-0.8b (loops, extra or missing text; see verify.py)"),
):
    if adapter is None and not no_adapter:
        raise typer.BadParameter("Pass --adapter <folder>, or --no-adapter to score the base model")
    if images is not None and xml is not None:
        raise typer.BadParameter("Use --images or --xml, not both")
    shard_i, shard_n = _parse_shard(shard)
    go_offline()
    cfg = load_config(config)
    if verify:  # fail now, not after generating
        from verify import _unit_check

        _unit_check(cfg["data"])
    pred_cfg = cfg.get("predict", {})
    max_new_tokens = max_new_tokens or pred_cfg.get("max_new_tokens", 512)
    # Extra decoding settings, e.g. {repetition_penalty: 1.2} or {no_repeat_ngram_size: 30} against loops.
    gen_kwargs = pred_cfg.get("generate", {})
    # Generate again, with these extra settings, only the answers that ended in a repetition
    # loop, e.g. {no_repeat_ngram_size: 12}. Other answers are not affected.
    retry_kwargs = pred_cfg.get("retry_loops")

    model, processor = load_model_and_processor(
        cfg["model"], quantization=pred_cfg.get("quantization", cfg["model"].get("quantization")), for_training=False
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    processor.tokenizer.padding_side = "left"  # required for batched generation
    formatter = Formatter(cfg["data"])
    run = "base" if adapter is None else adapter.parent.name
    shard_tag = f"__shard{shard_i}of{shard_n}" if shard_n > 1 else ""

    if xml is not None:
        out = out or Path("predictions") / f"{config.stem}__{run}__xml{shard_tag}.jsonl"
        transcribe_xml(model, processor, formatter, cfg["data"], xml, xml_out or xml.with_name(xml.name + "_transcribed"),
                       out, batch_size, max_new_tokens, gen_kwargs, retry_kwargs, shard_i, shard_n, skip_done)  # fmt: skip
        return

    if images is not None:
        paths = sorted(p for p in images.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        paths = paths[shard_i - 1 :: shard_n]
        if skip_done:
            done = [p for p in paths if p.with_suffix(".md").exists()]
            print(f"Skipping {len(done)} image(s) that already have a .md file")
            paths = [p for p in paths if not p.with_suffix(".md").exists()]
        rows = [{formatter.image_col: str(p)} for p in paths]
    else:
        splits = load_splits(cfg["data"])
        if split not in splits:
            raise typer.BadParameter(f"No '{split}' split. Available: {list(splits)}")
        rows = list(splits[split])
    if limit:
        rows = rows[:limit]

    out = out or Path("predictions") / f"{config.stem}__{run}__{'images' if images else split}{shard_tag}.jsonl"
    unicode_form = pred_cfg.get("unicode_normalize")  # e.g. NFC: compare texts in one Unicode form
    out.parent.mkdir(parents=True, exist_ok=True)

    from analysis import bag_of_words_errors  # word errors ignoring reading order
    from churro import to_text  # CHURRO-style XML answers are scored as plain text

    scores = {"exact_match": [], "relaxed_match": [], "cer": [], "nls": []}
    ref_chars, runaway, loops, retried, started = [], 0, 0, 0, time.time()
    bow_errors = ref_words = 0
    with out.open("a" if skip_done and images is not None else "w") as f:  # resuming: keep earlier records
        for i in tqdm(range(0, len(rows), batch_size), desc="Generating"):
            batch = rows[i:i + batch_size]
            preds, n_tokens, looped = _generate_with_retry(model, processor, formatter, batch, max_new_tokens,
                                                           gen_kwargs, retry_kwargs)  # fmt: skip
            retried += len(looped)
            for j, (row, pred) in enumerate(zip(batch, preds)):
                capped = n_tokens[j] >= max_new_tokens
                record = {"index": i + j, "prediction": pred, "tokens": n_tokens[j],
                          "retried": j in looped,
                          "hit_max_new_tokens": capped, "loop": capped and looks_like_loop(pred, n_tokens=n_tokens[j])}  # fmt: skip
                runaway += capped
                loops += record["loop"]
                if images is not None:
                    img_path = Path(row[formatter.image_col])
                    record["image"] = str(img_path)
                    img_path.with_suffix(".md").write_text(to_text(pred) + "\n")  # CHURRO XML -> text; .jsonl keeps it raw
                else:
                    ref = to_text(formatter.response_text(row))
                    pred = to_text(pred)
                    if unicode_form:  # score both texts in one Unicode form
                        pred, ref = unicodedata.normalize(unicode_form, pred), unicodedata.normalize(unicode_form, ref)
                    record.update(prompt=formatter.prompt_text(row), reference=ref)
                    record["exact_match"] = exact_match(pred, ref)
                    record["relaxed_match"] = relaxed_match(pred, ref)
                    record["cer"] = cer(pred, ref)
                    record["nls"] = nls(pred, ref)
                    e, w = bag_of_words_errors(pred, ref)
                    bow_errors, ref_words = bow_errors + e, ref_words + w
                    for k in scores:
                        scores[k].append(record[k])
                    ref_chars.append(max(len(ref), 1))
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()  # keep finished answers if the job runs out of time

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
            "split": split, "examples": len(rows), "max_new_tokens": max_new_tokens, "generate": gen_kwargs, "retry_loops": retry_kwargs, "retried": retried,
            "unicode_normalize": unicode_form,
            "cer": errors / sum(ref_chars), "cer_median": sorted(scores["cer"])[len(rows) // 2],
            "bow_error": bow_errors / max(ref_words, 1),
            "nls": sum(scores["nls"]) / len(rows), "exact_match": sum(scores["exact_match"]) / len(rows),
            "relaxed_match": sum(scores["relaxed_match"]) / len(rows),
            "hit_max_new_tokens": runaway, "loops": loops, "cut_off": runaway - loops, "seconds": round(time.time() - started, 1),
            "seconds_per_example": round((time.time() - started) / len(rows), 2),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }  # fmt: skip
        out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"  {'cer':14s} {summary['cer']:.4f}   (median per example: {summary['cer_median']:.4f})")
        print(f"  {'bow_error':14s} {summary['bow_error']:.4f}   (word errors ignoring order and line breaks)")
        print(f"  {'nls':14s} {summary['nls']:.4f}   (CHURRO's similarity score, approximately; higher is better)")
        if retried:
            print(f"  {retried} answer(s) ended in a loop and were generated again with {retry_kwargs}.")
        if runaway:
            print(f"  {runaway} answer(s) hit max_new_tokens={max_new_tokens}: {loops} repetition loop(s), "
                  f"{runaway - loops} cut off (raise max_new_tokens for those).")
        print(f"  {summary['seconds_per_example']} s per example. Summary: {out.with_suffix('.summary.json')}")

    if verify and rows:
        from verify import verify_predictions

        del model  # make room for the checker
        torch.cuda.empty_cache()
        print()
        verify_predictions(out, rows, formatter, cfg)


if __name__ == "__main__":
    typer.run(main)
