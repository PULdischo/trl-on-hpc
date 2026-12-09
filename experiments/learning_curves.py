"""Learning-curve experiments: how much transcribed data does fine-tuning need?

For each curve we train the same model on growing, nested subsets of training data
(50, 100, 250, ... pages) and score every run on the same held-out test pages.

    python experiments/learning_curves.py configs          # write one config per run
    python experiments/learning_curves.py fetch            # download everything the runs need
    python experiments/learning_curves.py submit --dry-run # show the Slurm jobs
    python experiments/learning_curves.py submit           # submit them
    python experiments/learning_curves.py collect          # results -> experiments/results.csv

Page curves use CHURRO-DS: training pages from CHURRO's train split, test pages from its
dev + test splits (60 pages per language and type). CHURRO-3B never saw those test pages,
so it can be compared fairly. The line curve uses CREMMA Medieval (ALTO, HTR-United).
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import typer
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXP = ROOT / "experiments"
app = typer.Typer(add_completion=False, no_args_is_help=True)

QWEN = "Qwen/Qwen2.5-VL-3B-Instruct"
CHURRO3B = "stanford-oval/churro-3B"
PAGE_PROMPT = "Transcribe all the text on this page, line by line. Keep the original spelling and abbreviations."
CHURRO_SYSTEM = "Transcribe the entirety of this historical document to XML format."  # CHURRO-3B's own prompt
LORA = {"r": 16, "alpha": 32, "dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}  # fmt: skip

CURVES = {
    "es_handwriting": {"kind": "churro", "language": "Spanish", "type": "handwriting",
                       "sizes": [50, 100, 250, 500, 1000], "seeds": {50: [1, 2, 3], 100: [1, 2, 3]}},
    "en_print": {"kind": "churro", "language": "English", "type": "print",
                 "sizes": [50, 100, 250, 500, 1000], "seeds": {50: [1, 2, 3], 100: [1, 2, 3]}},
    "cremma_lines": {"kind": "lines", "sizes": [250, 500, 1000, 2500, 5000, 10000],
                     "seeds": {250: [1, 2, 3], 500: [1, 2, 3]}},
}  # fmt: skip
SECONDS_PER_EXAMPLE = {"churro": 2.8, "lines": 0.32}  # measured on A100 (per example per epoch)
EPOCHS = 3


def churro_files(language: str, doc_type: str) -> dict:
    from churro import load_index

    idx = load_index()
    g = idx[(idx["main_language"] == language) & (idx["document_type"] == doc_type)]
    return {"train": sorted(g[g["split"] == "train"]["file"].unique()),
            "test": sorted(g[g["split"] != "train"]["file"].unique())}  # dev + test pages = our test set


def make_config(curve: str, spec: dict, n: int | None, seed: int, model: str) -> dict:
    name = run_name(n, seed, model)
    if spec["kind"] == "churro":
        data = {
            "source": "hub", "name": "stanford-oval/churro-dataset",
            "data_files": churro_files(spec["language"], spec["type"]),
            "train_split": "train", "test_split": "test", "response_column": "cleaned_transcription",
            "filters": [{"main_language": spec["language"], "document_type": spec["type"]}],
            "max_image_size": 1536, "subset_seed": seed,
        }  # fmt: skip
        if model == CHURRO3B:  # CHURRO-3B's own format: system prompt, image only, XML answer
            data |= {"system_prompt": CHURRO_SYSTEM, "prompt": "", "churro_output": "xml"}
        else:
            data |= {"prompt": PAGE_PROMPT, "churro_output": "text"}
        training = {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 8}
        predict = {"max_new_tokens": 4096 if model == CHURRO3B else 2048}
    else:
        data = {
            "source": "xml", "path": "data/cremma-medieval/data", "unit": "line",
            "xml_exclude": ["*.chocomufin.xml"],
            "exclude_types": ["GraphicZone", "SealZone", "DigitizationArtefactZone", "StampZone", "MusicZone", "DamageZone"],
            "min_chars": 2, "eval_fraction": 0.0, "test_fraction": 0.05, "seed": 42,
            "max_test_samples": 1000, "subset_seed": seed,
        }  # fmt: skip
        training = {"per_device_train_batch_size": 8, "gradient_accumulation_steps": 2}
        predict = {"max_new_tokens": 128}
    if n:
        data["max_train_samples"] = n
    return {
        "model": {"name": model, "quantization": "none"},
        "data": data,
        "lora": LORA,
        "training": {"output_dir": f"experiments/runs/{curve}/{name}", "num_train_epochs": EPOCHS,
                     "learning_rate": 1.0e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0.05,
                     "logging_steps": 5, "save_strategy": "no", "dataloader_num_workers": 4, **training},
        "predict": predict,
    }  # fmt: skip


def run_name(n, seed, model) -> str:
    prefix = "churro3b_" if model == CHURRO3B else ""
    return f"{prefix}n{n or 0}_s{seed}"


def runs():
    """Every (curve, n, seed, model) to run. n=0 means: score the base model only."""
    for curve, spec in CURVES.items():
        yield curve, spec, 0, 1, QWEN
        for n in spec["sizes"]:
            for seed in spec["seeds"].get(n, [1]):
                yield curve, spec, n, seed, QWEN
        if spec["kind"] == "churro":  # does starting from CHURRO-3B save data?
            yield curve, spec, 0, 1, CHURRO3B
            yield curve, spec, 100, 1, CHURRO3B


def config_path(curve, n, seed, model) -> Path:
    return EXP / "configs" / curve / f"{run_name(n, seed, model)}.yaml"


@app.command()
def configs():
    """Write one config per run to experiments/configs/."""
    count = 0
    for curve, spec, n, seed, model in runs():
        p = config_path(curve, n, seed, model)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(make_config(curve, spec, n, seed, model), sort_keys=False, allow_unicode=True))
        count += 1
    print(f"Wrote {count} configs under {EXP / 'configs'}")


@app.command()
def fetch():
    """Download what the runs need (login node): models, CHURRO files, CREMMA."""
    for model in (QWEN, CHURRO3B):
        subprocess.run([sys.executable, "fetch.py", "model", model], cwd=ROOT, check=True)
    for curve, spec in CURVES.items():
        if spec["kind"] == "churro":
            biggest = config_path(curve, max(spec["sizes"]), 1, QWEN)
            subprocess.run([sys.executable, "fetch.py", "config", str(biggest)], cwd=ROOT, check=True)
    if not (ROOT / "data/cremma-medieval/.git").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/HTR-United/cremma-medieval",
                        "data/cremma-medieval"], cwd=ROOT, check=True)  # fmt: skip


def _sbatch(args: list[str], dry: bool) -> str:
    print("  sbatch " + " ".join(args))
    if dry:
        return "DRY"
    out = subprocess.run(["sbatch", "--parsable", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.strip().split(";")[0]


GPU_TEST_MAX = 20  # gpu-test allows 25 queued jobs per user; leave room for other work
_gpu_test_used = 0


def _lane(minutes: float) -> list[str]:
    """gpu-test (starts fast, 1 h max) for short jobs while there is room, else a normal job with ~1.5x margin."""
    global _gpu_test_used
    if minutes <= 45 and _gpu_test_used < GPU_TEST_MAX:
        _gpu_test_used += 1
        return ["--qos=gpu-test", "--time=01:00:00"]
    m = max(int(minutes * 1.5) + 10, 70)  # jobs <= 1 h are routed to gpu-test anyway
    return [f"--time={m // 60:02d}:{m % 60:02d}:00"]


@app.command()
def submit(dry_run: bool = typer.Option(False, help="Only print the sbatch commands"),
           only: str = typer.Option(None, help="Only this curve"),
           skip_done: bool = typer.Option(True, help="Skip runs that already have results")):  # fmt: skip
    """Submit a training job and a scoring job (after it) for every run."""
    global _gpu_test_used
    lines = subprocess.run(["squeue", "--me", "-h", "-o", "%j %q"], capture_output=True, text=True).stdout.splitlines()
    queued = {ln.split()[0] for ln in lines}
    _gpu_test_used = sum(ln.endswith(" gpu-test") for ln in lines)
    for curve, spec, n, seed, model in runs():
        if only and curve != only:
            continue
        cfg_path = config_path(curve, n, seed, model).relative_to(ROOT)
        name = run_name(n, seed, model)
        pred_out = f"experiments/predictions/{curve}/{name}.jsonl"
        if skip_done and (ROOT / pred_out).with_suffix(".summary.json").exists():
            continue
        if f"lc-{curve}-{name}" in queued:
            continue
        common = ["--constraint=nomig", f"--job-name=lc-{curve}-{name}"]
        dep = []
        if n:
            minutes = n * EPOCHS * SECONDS_PER_EXAMPLE[spec["kind"]] / 60 + 8  # + model loading
            job = _sbatch([*common, *_lane(minutes), "train.slurm", str(cfg_path)], dry_run)
            dep = [f"--dependency=afterok:{job}"]
        adapter = ["--adapter", f"experiments/runs/{curve}/{name}/final"] if n else ["--no-adapter"]
        # Whole pages: ~20-40 s each to generate (CHURRO-3B writes longer XML). Lines: fast.
        pred_minutes = 60 * (40 if model == CHURRO3B else 20) / 60 + 8 if spec["kind"] == "churro" else 15
        batch = ["--batch-size", "4"] if spec["kind"] == "churro" else ["--batch-size", "32"]
        _sbatch([*common, *_lane(pred_minutes), *dep, "predict.slurm", str(cfg_path), *adapter, *batch,
                 "--out", pred_out], dry_run)  # fmt: skip


FIT_CHARS = 5000  # pages longer than this can't be transcribed within max_new_tokens=2048


def _fitting_pages(pred_file: Path, max_new_tokens: int) -> dict:
    """Scores on test examples short enough to transcribe in one answer: the same examples for every
    model. Whole newspaper pages (up to ~38,000 characters) would otherwise dominate corpus CER."""
    from predict import looks_like_loop

    recs = [json.loads(line) for line in pred_file.open()]
    capped = [r for r in recs if r["tokens"] >= max_new_tokens]
    out = {"loops": sum(looks_like_loop(r["prediction"]) for r in capped)}
    out["cut_off"] = len(capped) - out["loops"]
    fit = [r for r in recs if len(r["reference"]) <= FIT_CHARS]
    if not fit:
        return out
    chars = [max(len(r["reference"]), 1) for r in fit]
    return out | {"fit_examples": len(fit),
            "fit_cer": round(sum(r["cer"] * n for r, n in zip(fit, chars)) / sum(chars), 4),
            "fit_nls": round(sum(r["nls"] for r in fit) / len(fit), 4),
            "fit_capped": sum(r["tokens"] >= max_new_tokens for r in fit)}  # fmt: skip


@app.command()
def rescore():
    """Recompute the scores of every saved prediction (CPU only), e.g. after a change to
    churro.to_text. Uses the stored raw answers and references; nothing is regenerated."""
    from churro import to_text
    from predict import cer, exact_match, looks_like_loop, nls, relaxed_match

    for summ in sorted((EXP / "predictions").glob("*/*.summary.json")):
        if summ.name.endswith(".verify.summary.json"):
            continue
        pred = summ.with_name(summ.name.replace(".summary.json", ".jsonl"))
        s = json.loads(summ.read_text())
        recs = [json.loads(line) for line in pred.open()]
        for r in recs:
            p, ref = to_text(r["prediction"]), r["reference"]
            r |= {"exact_match": exact_match(p, ref), "relaxed_match": relaxed_match(p, ref),
                  "cer": cer(p, ref), "nls": nls(p, ref)}  # fmt: skip
            r["hit_max_new_tokens"] = r["tokens"] >= s["max_new_tokens"]
            r["loop"] = r["hit_max_new_tokens"] and looks_like_loop(r["prediction"])
        chars = [max(len(r["reference"]), 1) for r in recs]
        old = s["cer"]
        s |= {"cer": sum(r["cer"] * n for r, n in zip(recs, chars)) / sum(chars),
              "cer_median": sorted(r["cer"] for r in recs)[len(recs) // 2],
              "nls": sum(r["nls"] for r in recs) / len(recs),
              "exact_match": sum(r["exact_match"] for r in recs) / len(recs),
              "relaxed_match": sum(r["relaxed_match"] for r in recs) / len(recs),
              "loops": sum(r["loop"] for r in recs)}  # fmt: skip
        s["cut_off"] = s["hit_max_new_tokens"] - s["loops"]
        pred.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
        summ.write_text(json.dumps(s, indent=2) + "\n")
        if abs(old - s["cer"]) > 1e-6:
            print(f"  {summ.parent.name}/{pred.stem}: CER {old:.3f} -> {s['cer']:.3f}")


@app.command()
def collect():
    """Gather scores and training times into experiments/results.csv."""
    rows = []
    for curve, spec, n, seed, model in runs():
        name = run_name(n, seed, model)
        summ = EXP / "predictions" / curve / f"{name}.summary.json"
        train = EXP / "runs" / curve / name / "final" / "train_results.json"
        row = {"curve": curve, "model": model, "train_examples": n, "seed": seed}
        if summ.exists():
            s = json.loads(summ.read_text())
            row |= {k: s.get(k) for k in ("cer", "cer_median", "nls", "examples", "hit_max_new_tokens",
                                          "seconds_per_example", "gpu")}  # fmt: skip
            row |= _fitting_pages(summ.with_name(f"{name}.jsonl"), s["max_new_tokens"])
        if train.exists():
            t = json.loads(train.read_text())
            row |= {"train_minutes": round(t["seconds"] / 60, 1), "train_gpu": t["gpu"],
                    "peak_gpu_memory_gb": t["peak_gpu_memory_gb"], "steps": t["steps"]}  # fmt: skip
        rows.append(row)
    out = EXP / "results.csv"
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    done = sum("cer" in r for r in rows)
    print(f"{done} of {len(rows)} runs have results -> {out}")
    for r in rows:
        if "cer" in r:
            print(f"  {r['curve']:15} {r['model'].split('/')[-1]:24} n={r['train_examples']:<6} s={r['seed']} "
                  f"CER={r['cer']:.3f} med={r['cer_median']:.3f} NLS={r['nls']:.3f} | fit({r.get('fit_examples')}) "
                  f"CER={r.get('fit_cer', 0):.3f} | loops={r.get('loops')} cut={r.get('cut_off')} | train={r.get('train_minutes', '-')} min")


if __name__ == "__main__":
    app()
