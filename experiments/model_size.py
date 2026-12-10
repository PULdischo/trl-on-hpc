"""Experiment S: does a bigger / newer open model beat Qwen2.5-VL-3B on the same test sets?

Same tasks, splits, prompts and LoRA recipe as the learning curves (experiments/learning_curves.py);
only the model changes. LoRA uses preset:language+vision_mlp, which on Qwen2.5-VL-3B selects
exactly the 348 layers the 3B runs trained (see common.LORA_PRESETS), and the equivalent layers
on the other architectures.

    python experiments/model_size.py configs            # write experiments/configs/size/...
    python experiments/model_size.py submit --dry-run   # show the sbatch commands
    python experiments/model_size.py submit             # stage 1: zero-shot all + 8B fine-tunes
    python experiments/model_size.py submit --stage 2   # 27B QLoRA fine-tunes
    python experiments/model_size.py collect            # -> experiments/size_results.csv (+ 3B and API rows)
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import typer
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learning_curves import FIT_CHARS, CURVES, EPOCHS, EXP, ROOT, SECONDS_PER_EXAMPLE, _lane, _sbatch, make_config  # noqa: E402

app = typer.Typer(add_completion=False, no_args_is_help=True)

# speed: training / prediction time relative to the 3B (estimates; refined after stage 1).
MODELS = {
    "qwen3vl8b": {"name": "Qwen/Qwen3-VL-8B-Instruct", "train_quant": "none", "gpus": 1,
                  "train_speed": 2.5, "predict_speed": 2.5, "page_batch": 4, "line_batch": 32},
    "qwen38_27b": {"name": "Qwen/Qwen3.8-27B", "train_quant": "4bit", "gpus": 1,
                   "train_speed": 10, "predict_speed": 6, "page_batch": 2, "line_batch": 16},
    # 56.8B stored parameters: bf16 prediction needs 2 x 80 GB. Its experts are fused 3-D weights that
    # LoRA presets and 4-bit can't reach, so it is scored zero-shot only (see CASE_STUDIES_PLAN.md).
    "qwen4_35b_a3b": {"name": "Qwen/Qwen4-35B-A3B", "train_quant": None, "gpus": 2,
                      "train_speed": None, "predict_speed": 4, "page_batch": 2, "line_batch": 4,
                      # its default processor is custom code; tokenizer-compat/ works with built-in classes
                      "tokenizer_subfolder": "tokenizer-compat", "mem": "200G", "max_memory_per_gpu": "60GiB"},  # weights pass through host RAM
}  # fmt: skip
TRAIN_SIZE = {"es_handwriting": 100, "en_print": 50, "cremma_lines": 1000}  # one point on each 3B curve
STAGE = {1: [("qwen3vl8b", True), ("qwen38_27b", False), ("qwen4_35b_a3b", False)], 2: [("qwen38_27b", True)]}


def runs(stage: int | None = None):
    """(curve, model key, n) for every run; n=0 is zero-shot."""
    for st in [stage] if stage else sorted(STAGE):
        for key, train in STAGE[st]:
            for curve in CURVES:
                if st == 1:
                    yield curve, key, 0
                if train:
                    yield curve, key, TRAIN_SIZE[curve]


def name(key: str, n: int) -> str:
    return f"{key}_n{n}_s1"


def config_path(curve: str, key: str, n: int) -> Path:
    return EXP / "configs" / "size" / curve / f"{name(key, n)}.yaml"


def make(curve: str, key: str, n: int) -> dict:
    m = MODELS[key]
    cfg = make_config(curve, CURVES[curve], n, 1, m["name"])
    cfg["model"] = {"name": m["name"], "quantization": m["train_quant"] if n else "none",
                    "chat_template_kwargs": {"enable_thinking": False}}  # fmt: skip
    for k in ("tokenizer_subfolder", "max_memory_per_gpu"):
        if m.get(k):
            cfg["model"][k] = m[k]
    cfg["lora"] = {**cfg["lora"], "target_modules": "preset:language+vision_mlp"}
    cfg["training"]["output_dir"] = f"experiments/runs/size/{curve}/{name(key, n)}"
    if m["train_quant"] == "4bit":
        cfg["training"]["gradient_checkpointing"] = True
    cfg["predict"]["quantization"] = "none"  # score in bf16, also after 4-bit (QLoRA) training
    return cfg


@app.command()
def configs():
    count = 0
    for curve, key, n in runs():
        p = config_path(curve, key, n)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(make(curve, key, n), sort_keys=False, allow_unicode=True))
        count += 1
    print(f"Wrote {count} configs under {EXP / 'configs' / 'size'}")


@app.command()
def submit(stage: int = typer.Option(1), dry_run: bool = typer.Option(False),
           model: list[str] = typer.Option(None, help="Only these model keys, e.g. qwen3vl8b")):
    import learning_curves

    lines = subprocess.run(["squeue", "--me", "-h", "-o", "%j %q"], capture_output=True, text=True).stdout.splitlines()
    queued = {ln.split()[0] for ln in lines}
    learning_curves._gpu_test_used = sum(ln.endswith(" gpu-test") for ln in lines)
    for curve, key, n in runs(stage):
        if model and key not in model:
            continue
        m, kind = MODELS[key], CURVES[curve]["kind"]
        cfg_path = config_path(curve, key, n).relative_to(ROOT)
        pred_out = f"experiments/predictions/size/{curve}/{name(key, n)}.jsonl"
        job_name = f"sz-{curve}-{name(key, n)}"
        if (ROOT / pred_out).with_suffix(".summary.json").exists() or job_name in queued:
            continue
        common = ["--constraint=gpu80", f"--job-name={job_name}"] + ([f"--mem={m['mem']}"] if m.get("mem") else [])
        dep = []
        if n:
            minutes = n * EPOCHS * SECONDS_PER_EXAMPLE[kind] * m["train_speed"] / 60 + 15
            job = _sbatch([*common, *learning_curves._lane(minutes), "--gres=gpu:1", "train.slurm", str(cfg_path)],
                          dry_run)  # fmt: skip
            dep = [f"--dependency=afterok:{job}"]
        adapter = ["--adapter", f"experiments/runs/size/{curve}/{name(key, n)}/final"] if n else ["--no-adapter"]
        base = 20 if kind == "churro" else 3  # 3B minutes for the whole test set
        pred_minutes = base * m["predict_speed"] + 15
        batch = m["page_batch"] if kind == "churro" else m["line_batch"]
        Path(ROOT / pred_out).parent.mkdir(parents=True, exist_ok=True)
        _sbatch([*common, *learning_curves._lane(pred_minutes), f"--gres=gpu:{m['gpus']}", *dep, "predict.slurm",
                 str(cfg_path), *adapter, "--batch-size", str(batch), "--out", pred_out], dry_run)  # fmt: skip


@app.command()
def collect():
    """One table: 3B (from the learning curves), the open models, and the API models (same items)."""
    rows = []
    three_b = {"es_handwriting": [0, 100], "en_print": [0, 50], "cremma_lines": [0, 1000]}
    for curve, sizes in three_b.items():
        for n in sizes:
            for prefix, model in (("", "Qwen/Qwen2.5-VL-3B-Instruct"), ("churro3b_", "stanford-oval/churro-3B")):
                f = EXP / "predictions" / curve / f"{prefix}n{n}_s1.jsonl"
                if f.exists():
                    rows.append(_row(curve, model, n, "local", f))
    for curve, key, n in runs():
        f = EXP / "predictions" / "size" / curve / f"{name(key, n)}.jsonl"
        if f.exists() and f.with_suffix(".summary.json").exists():
            rows.append(_row(curve, MODELS[key]["name"], n, "local", f))
    for f in sorted((EXP / "predictions" / "api").glob("*/*__k*.jsonl")):
        model, shots = f.stem.rsplit("__k", 1)
        rows.append(_row(f.parent.name, model, 0, f"api k={shots}", f))
    # every model also scored on exactly the items the API models saw, so the numbers are comparable
    api_items = {}
    for r in rows:
        if r["setting"] == "api k=0":
            api_items.setdefault(r["curve"], set()).update(r.pop("_indices"))
    for r in rows:
        idx = api_items.get(r["curve"])
        recs = r.pop("_recs")
        r.pop("_indices", None)
        same = [x for x in recs if idx is None or x["index"] in idx]
        r |= _scores(same, prefix="same_items_")
        # pages short enough that no model was cut off by its output limit (as in the learning curves)
        r |= _scores([x for x in same if len(x["reference"]) <= FIT_CHARS], prefix="same_fit_")
        # failures (loops, cut-offs, empty answers, refusals) counted apart, then CER on the rest, so
        # how long a runaway answer gets (2,048 tokens locally, 16,384 via API) doesn't decide the ranking
        r["same_failed"] = sum(_failed(x) for x in same)
        r |= _scores([x for x in same if not _failed(x)], prefix="same_ok_")
    out = EXP / "size_results.csv"
    keys = list(rows[0])
    for r in rows:
        keys += [k for k in r if k not in keys]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {out}")
    for r in rows:
        print(f"  {r['curve']:15} {r['model'].split('/')[-1]:26} {r['setting']:9} n={r['train_examples']:<5} "
              f"items={r['examples']:<4} CER={r['cer']:.3f} med={r['cer_median']:.3f} | "
              f"same items ({r['same_items_examples']}): CER={r['same_items_cer']:.3f} med={r['same_items_cer_median']:.3f} | "
              f"failed {r['same_failed']:3d} | ok ({r['same_ok_examples']}): CER={r['same_ok_cer']:.3f} med={r['same_ok_cer_median']:.3f}")


REFUSALS = {"RECITATION", "SAFETY", "CONTENT_FILTER", "REFUSAL", "PROHIBITED_CONTENT"}


def _failed(x: dict) -> bool:
    return bool(x.get("loop") or x.get("hit_max_new_tokens") or not x["prediction"].strip()
                or (x.get("finish") or "").upper() in REFUSALS)


def _scores(recs: list[dict], prefix: str = "") -> dict:
    if not recs:
        return {f"{prefix}examples": 0, f"{prefix}cer": float("nan"), f"{prefix}cer_median": float("nan")}
    ref = [max(len(x["reference"]), 1) for x in recs]
    cers = sorted(x["cer"] for x in recs)
    return {f"{prefix}examples": len(recs), f"{prefix}cer": sum(x["cer"] * n for x, n in zip(recs, ref)) / sum(ref),
            f"{prefix}cer_median": cers[len(cers) // 2]}  # fmt: skip


def _row(curve, model, n, setting, f: Path) -> dict:
    latest = {}  # api_predict.py --redo-capped appends a new record for an item: keep the latest
    for line in f.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            latest[rec["index"]] = rec
    recs = [latest[i] for i in sorted(latest)]
    row = {"curve": curve, "model": model, "setting": setting, "train_examples": n} | _scores(recs)
    row["loops"] = sum(bool(x.get("loop")) for x in recs)
    row["cut_off"] = sum(bool(x.get("hit_max_new_tokens")) for x in recs) - row["loops"]
    for k in ("input_tokens", "output_tokens", "reasoning_tokens"):
        if recs and k in recs[0]:
            row[k] = sum(x.get(k) or 0 for x in recs)
    summ = f.with_suffix(".summary.json")
    if summ.exists():
        row["seconds_per_example"] = json.loads(summ.read_text()).get("seconds_per_example")
    row["_recs"], row["_indices"] = recs, {x["index"] for x in recs}
    return row


if __name__ == "__main__":
    app()
