"""Check transcriptions against their page images with ocr-decision-0.8b (optional).

`davanstrien/ocr-decision-0.8b <https://huggingface.co/davanstrien/ocr-decision-0.8b>`_ is a
small (0.8B, Apache-2.0) model that answers yes/no questions about a page image and a
transcription in one forward pass, without generating text. We ask it:

* ``loop``      – is the transcription stuck repeating itself?
* ``extra``     – does it contain text that is not on the page (hallucination, wrong page)?
* ``omission``  – is a block of text on the page missing from it?
* ``has_text``  – is there any text on the page at all? (low = blank page)

Scores are probabilities; because the model is calibrated with T = 2.5, confident answers sit
around 0.15 / 0.85 rather than 0 / 1. It works on whole pages (or regions), not single lines.

    # 1. Check a model's transcriptions (no ground truth needed), e.g. of a new collection:
    python verify.py predictions predictions/run.jsonl --config configs/my.yaml
    # 2. Check training data before fine-tuning: partly transcribed pages, blank pages,
    #    images paired with the wrong transcription:
    python verify.py data configs/my.yaml --split train
    # 3. Pool checked predictions that have references, to see how well the checks work
    #    on your material and pick a threshold:
    python verify.py report predictions/*.verify.jsonl

On Della, run 1 and 2 as Slurm jobs: ``sbatch verify.slurm predictions ...``. ``predict.py
--verify`` runs check 1 right after generating. Fetch the model first on the login node:
``python fetch.py model davanstrien/ocr-decision-0.8b``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)

MODEL_ID = "davanstrien/ocr-decision-0.8b"
TEMPERATURE = 2.5  # the model's calibration.json, for yes/no questions
MAX_TEXT = 6000  # characters of transcription the model reads (as in its own audit script)
MAX_SIDE = 1024  # image size it was trained and evaluated at

# Wording from the model card; the model was trained on these phrasings.
QUESTIONS = {
    "loop": ("Is this transcription stuck in a loop, repeating a pattern again and again instead of reading new text?", True),  # noqa: E501
    "extra": ("Does this transcription contain text that is not printed on the page?", True),
    "omission": ("Is a block of printed text on this page missing from the transcription?", True),
    "has_text": ("Is there printed text on this page?", False),
}  # fmt: skip
SYSTEM = ("Apply the question to the state. Choose exactly one of the listed options. "
          "Respond with only its uppercase letter, with no explanation or reasoning.")  # fmt: skip
OPTIONS = ("Options:\nA. yes: the statement is true / the answer is yes\n"
           "B. no: the statement is false / the answer is no\n\nAnswer with one letter: A, B.")  # fmt: skip


class PageVerifier:
    """Scores (page image, transcription) pairs. Mirrors the model's own audit_pdf.py."""

    def __init__(self, model_id: str = MODEL_ID):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto", use_kernels=False
        ).eval()
        tok = self.processor.tokenizer
        self.slots = [tok.encode(c, add_special_tokens=False)[0] for c in ("A", "B")]

    def _prompt(self, question: str, text: str | None) -> str:
        tail = (f'",\n  "ocr_transcription": {json.dumps(text[:MAX_TEXT], ensure_ascii=False)}\n}}\n</state>'
                if text is not None else '"\n}\n</state>')  # fmt: skip
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": '<state>\n{\n  "page": "'},
                {"type": "image"},
                {"type": "text", "text": f"{tail}\n\nQuestion: {question}\n\n{OPTIONS}"},
            ]},
        ]  # fmt: skip
        return self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def score(self, image, text: str, questions=("loop", "extra", "omission", "has_text")) -> dict[str, float]:
        image = image.convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        out = {}
        for key in questions:
            question, needs_text = QUESTIONS[key]
            prompt = self._prompt(question, text if needs_text else None)
            inputs = self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.model.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits[0, -1, self.slots].float()
            out[f"p_{key}"] = round(float(self.torch.softmax(logits / TEMPERATURE, dim=-1)[0]), 4)
        return out


# --------------------------------------------------------------------------- #
# Flags and simple statistics
# --------------------------------------------------------------------------- #
def thresholds(cfg: dict | None) -> dict[str, float]:
    """``verify: {threshold: 0.5}`` in the config, or one per check: ``{threshold: {omission: 0.6}}``."""
    t = ((cfg or {}).get("verify") or {}).get("threshold", 0.5)
    # "Is there printed text?" scores real handwritten pages as low as 0.3, so a page only
    # counts as blank below 0.25. A single number sets the other three checks.
    base = {"loop": 0.5, "extra": 0.5, "omission": 0.5, "has_text": 0.25}
    return base | t if isinstance(t, dict) else base | {k: float(t) for k in ("loop", "extra", "omission")}


def flags(scores: dict, t: dict[str, float], checks=("loop", "extra", "omission")) -> list[str]:
    found = [k for k in checks if f"p_{k}" in scores and scores[f"p_{k}"] >= t[k]]
    if "p_has_text" in scores and scores["p_has_text"] < t["has_text"]:
        found.append("blank")
    return found


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """Area under the ROC curve (rank-based, ties averaged). None if only one class is present."""
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return round((sum(r for r, y in zip(ranks, labels) if y) - pos * (pos + 1) / 2) / (pos * neg), 4)


def best_threshold(scores: list[float], labels: list[bool]) -> dict | None:
    """The threshold with the best F1 for flagging the positive class, with its precision and recall."""
    if not any(labels):
        return None
    best = None
    for t in sorted(set(scores)):
        tp = sum(s >= t and y for s, y in zip(scores, labels))
        fp = sum(s >= t and not y for s, y in zip(scores, labels))
        fn = sum(s < t and y for s, y in zip(scores, labels))
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if best is None or f1 > best["f1"]:
            best = {"threshold": t, "f1": round(f1, 3), "precision": round(tp / (tp + fp), 3),
                    "recall": round(tp / (tp + fn), 3)}  # fmt: skip
    return best


BAD_CER = 0.2  # a page "needs review" if more than 1 in 5 characters is wrong


def evaluate(records: list[dict]) -> dict:
    """How well the checks find bad transcriptions, for records that have a reference."""
    from predict import looks_like_loop

    recs = [r for r in records if "cer" in r and "p_loop" in r]
    if not recs:
        return {}
    loop = [bool(r["hit_max_new_tokens"] and looks_like_loop(r["prediction"], n_tokens=r.get("tokens"))) for r in recs]
    bad = [r["cer"] > BAD_CER for r in recs]
    worst = [max(r["p_loop"], r["p_extra"], r["p_omission"]) for r in recs]
    return {
        "examples": len(recs),
        "loops": sum(loop),
        f"cer_over_{BAD_CER}": sum(bad),
        "auroc": {
            "p_loop_vs_loops": auroc([r["p_loop"] for r in recs], loop),
            f"p_extra_vs_cer_over_{BAD_CER}": auroc([r["p_extra"] for r in recs], bad),
            f"p_omission_vs_cer_over_{BAD_CER}": auroc([r["p_omission"] for r in recs], bad),
            f"any_check_vs_cer_over_{BAD_CER}": auroc(worst, bad),
        },
        "best_threshold": {
            "p_loop_for_loops": best_threshold([r["p_loop"] for r in recs], loop),
            f"any_check_for_cer_over_{BAD_CER}": best_threshold(worst, bad),
        },
    }


# --------------------------------------------------------------------------- #
# 1. Check a model's transcriptions
# --------------------------------------------------------------------------- #
def _with_limit_flags(records: list[dict], pred_file: Path) -> list[dict]:
    """Older predictions files don't say which answers hit max_new_tokens; their summary does."""
    summary = pred_file.with_name(pred_file.name.replace(".verify", "")).with_suffix(".summary.json")
    limit = json.loads(summary.read_text())["max_new_tokens"] if summary.exists() else None
    for r in records:
        if "hit_max_new_tokens" not in r:
            r["hit_max_new_tokens"] = bool(limit and r.get("tokens", 0) >= limit)
    return records


def verify_predictions(pred_file: Path, rows: list, formatter, cfg: dict, verifier: PageVerifier | None = None,
                       out: Path | None = None) -> dict:  # fmt: skip
    """Score every prediction in ``pred_file`` against its page image. ``rows`` are the rows the
    predictions were made from (the test split, or ``[{"image": path}]`` for new images)."""
    from churro import to_text

    records = _with_limit_flags([json.loads(line) for line in pred_file.open()], pred_file)
    verifier = verifier or PageVerifier()
    t = thresholds(cfg)
    out = out or pred_file.with_suffix(".verify.jsonl")
    started = time.time()
    with out.open("w") as f:
        for rec in records:
            row = {formatter.image_col: rec["image"]} if "image" in rec else rows[rec["index"]]
            rec |= verifier.score(formatter.image(row), to_text(rec["prediction"]))
            rec["flags"] = flags(rec, t)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    flagged = [r for r in records if r["flags"]]
    summary = {
        "predictions": str(pred_file), "verifier": MODEL_ID, "thresholds": t, "examples": len(records),
        "flagged": len(flagged), "by_flag": {k: sum(k in r["flags"] for r in records)
                                              for k in ("loop", "extra", "omission", "blank")},
        "seconds_per_example": round((time.time() - started) / max(len(records), 1), 3),
    } | ({"evaluation": evaluate(records)} if any("cer" in r for r in records) else {})  # fmt: skip
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Checked {len(records)} transcriptions with {MODEL_ID}: {len(flagged)} flagged "
          f"({', '.join(f'{k} {v}' for k, v in summary['by_flag'].items() if v) or 'none'}).")
    if flagged:
        print("  Review first (highest score first):")
        for r in sorted(flagged, key=lambda r: -max(r["p_loop"], r["p_extra"], r["p_omission"]))[:10]:
            name = r.get("image", f"test example {r['index']}")
            print(f"    {name}: {', '.join(r['flags'])}")
    print(f"  Scores: {out}")
    return summary


def _unit_check(data_cfg: dict) -> None:
    units = {s.get("unit", data_cfg.get("unit", "page")) for s in data_cfg.get("sources") or [data_cfg]}
    if "line" in units:
        raise typer.BadParameter("ocr-decision-0.8b checks pages or regions, not single lines (data.unit: line).")


@app.command()
def predictions(
    files: list[Path] = typer.Argument(..., help="predictions .jsonl file(s) from predict.py"),
    config: Path = typer.Option(..., help="The config the predictions were made with"),
    split: str = typer.Option("test", help="The split they were made on (ignored for --images runs)"),
):
    """Check transcriptions against their page images; flag loops, extra and missing text."""
    from common import go_offline, load_config
    from data import Formatter, load_splits

    go_offline()
    cfg = load_config(config)
    _unit_check(cfg["data"])
    rows = None
    verifier = PageVerifier()
    for pred_file in files:
        if rows is None and '"image"' not in pred_file.open().readline():
            rows = load_splits(cfg["data"])[split]
        verify_predictions(pred_file, rows, Formatter(cfg["data"]), cfg, verifier)


# --------------------------------------------------------------------------- #
# 2. Check training data
# --------------------------------------------------------------------------- #
@app.command()
def data(
    config: Path = typer.Argument(..., help="Training config"),
    split: str = typer.Option("train", help="Which split to check"),
    limit: int = typer.Option(None, help="Only check the first N examples"),
    out: Path = typer.Option(None, help="Default: checks/<config>__<split>.jsonl"),
):
    """Check ground-truth pairs: blank pages, partly transcribed pages, wrong image/text pairs."""
    from churro import to_text
    from common import go_offline, load_config
    from data import Formatter, load_splits, row_id

    go_offline()
    cfg = load_config(config)
    _unit_check(cfg["data"])
    rows = load_splits(cfg["data"])[split]
    formatter = Formatter(cfg["data"])
    verifier = PageVerifier()
    t = thresholds(cfg)
    out = out or Path("checks") / f"{config.stem}__{split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(rows), limit or len(rows))
    flagged = []
    with out.open("w") as f:
        for i in range(n):
            row = rows[i]
            rec = {"id": row_id(row), **verifier.score(formatter.image(row), to_text(formatter.response_text(row)),
                                                     questions=("extra", "omission", "has_text"))}  # fmt: skip
            rec["flags"] = flags(rec, t, checks=("extra", "omission"))
            if rec["flags"]:
                flagged.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{n} checked, {len(flagged)} flagged")
    exclude = out.with_name(f"{out.stem}__exclude.txt")
    exclude.write_text("".join(f"{r['id']}\n" for r in flagged))
    print(f"\nChecked {n} {split} examples: {len(flagged)} flagged "
          f"(blank {sum('blank' in r['flags'] for r in flagged)}, "
          f"omission {sum('omission' in r['flags'] for r in flagged)}, "
          f"extra {sum('extra' in r['flags'] for r in flagged)}).")
    print(f"  Scores for every example: {out}")
    if flagged:
        print(f"  Flagged ids: {exclude}\n  Look at a few of them. To leave them out of training, add to the data section:\n"
              f"    exclude: {exclude}")  # fmt: skip


# --------------------------------------------------------------------------- #
# 3. How well do the checks work on your material?
# --------------------------------------------------------------------------- #
@app.command()
def report(files: list[Path] = typer.Argument(..., help=".verify.jsonl files with references"),
           out: Path = typer.Option(None, help="Write the result as JSON here")):  # fmt: skip
    """Pool checked predictions that have references; report AUROC and the best thresholds,
    overall and for each folder of predictions (e.g. one per collection)."""
    groups: dict[str, list] = {}
    for p in files:
        groups.setdefault(p.parent.name, []).extend(_with_limit_flags([json.loads(x) for x in p.open()], p))
    result = {"files": len(files)} | evaluate([r for g in groups.values() for r in g])
    if len(groups) > 1:
        result["by_folder"] = {name: evaluate(recs) for name, recs in groups.items()}
    print(json.dumps(result, indent=2))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    app()
