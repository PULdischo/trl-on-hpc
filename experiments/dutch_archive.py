"""Case study B: a model for one Dutch archive, and whether CHURRO's Dutch saves pages.

Target archive: Nationaal Archief, Staten-Generaal 1.01.02 (1576-1796), 904 PAGE XML pages,
CC BY 4.0, zenodo 19551834 -> data/nl-staten-generaal. CHURRO-DS has no pages from it
(its Nationaal Archief pages are all from the VOC archive, 1.04.02).
Second archive, for "does specialising cost general ability?": Ministerie van Kolonien
2.10.01/02 (1814-1900), zenodo 19549948 -> data/nl-kolonien.

The pages are a random sample from the whole archive (814 inventory numbers for 904 pages).
The test pages come from inventory numbers that no training page comes from.

    python experiments/dutch_archive.py split               # train/test folders (symlinks)
    python experiments/dutch_archive.py configs
    python fetch.py config experiments/configs/dutch_archive/qwen3vl8b_mix_n100.yaml   # CHURRO Dutch files
    python experiments/dutch_archive.py submit --stage 1 [--dry-run]
    python experiments/dutch_archive.py collect             # -> experiments/dutch_archive_results.csv
"""

from __future__ import annotations

import csv
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import typer
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learning_curves import EXP, ROOT, _sbatch, churro_files  # noqa: E402

app = typer.Typer(add_completion=False, no_args_is_help=True)
NAME = "dutch_archive"
SG_PAGES = ROOT / "data/nl-staten-generaal/gt_totaal/page"
SG = "data/nl-staten-generaal/split"
KOL_PAGES = ROOT / "data/nl-kolonien/gt_2.10.01_2.10.02/page"
KOL = "data/nl-kolonien/split"
TEST_PAGES = 60  # like the Spanish test set; page predictions are the main cost

QWEN8B = "Qwen/Qwen3-VL-8B-Instruct"
CHURRO3B = "stanford-oval/churro-3B"
PAGE_PROMPT = "Transcribe all the text on this page, line by line. Keep the original spelling and abbreviations."
CHURRO_SYSTEM = "Transcribe the entirety of this historical document to XML format."
EXCLUDE = ["GraphicZone", "SealZone", "DigitizationArtefactZone", "StampZone", "MusicZone", "DamageZone"]

# run -> (model, archive training pages, {extra}); stage 1 is about 8-9 A100-hours
RUNS = {
    "qwen3vl8b_n0": (QWEN8B, 0, {"stage": 1}),
    "churro3b_n0": (CHURRO3B, 0, {"stage": 1}),
    **{f"qwen3vl8b_n{n}": (QWEN8B, n, {"stage": 1}) for n in (50, 100, 500)},  # archive only (route A)
    "churro3b_n100": (CHURRO3B, 100, {"stage": 1}),  # specialise the specialist (route C)
    "churro3b_n500": (CHURRO3B, 500, {"stage": 1}),
    "churro3b_n100_lr5e-4": (CHURRO3B, 100, {"stage": 1, "lr": 5e-4}),  # Spanish: CHURRO-3B barely moved at 1e-4
    "qwen3vl8b_mix_n100": (QWEN8B, 100, {"stage": 1, "churro": 1000}),  # archive + CHURRO Dutch (route B)
    # stage 2, after looking at stage 1
    "churro3b_n500_lr5e-4": (CHURRO3B, 500, {"stage": 2, "lr": 5e-4}),
    "churro3b_n844_lr5e-4": (CHURRO3B, 844, {"stage": 2, "lr": 5e-4}),  # every training page: can it catch GPT-6.2?
    "qwen3vl8b_mix_n500": (QWEN8B, 500, {"stage": 2, "churro": 1000}),
    # not run: stage 1 showed 50-100 archive pages are the weakest point for both models
    "churro3b_n50": (CHURRO3B, 50, {"stage": 3}),
    "qwen3vl8b_mix_n50": (QWEN8B, 50, {"stage": 3, "churro": 1000}),
}
# B4: the same models on other material. Stage 2.
OTHER_TESTS = ["kolonien", "churro_nl"]


def _inventory(xml: Path) -> str:
    return re.search(r"NL-HaNA_[\d.]+_(\w+?)_\d+$", xml.stem).group(1)


def _link(xmls: list[Path], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for x in xmls:
        # the Zenodo zips keep images one folder above the PAGE XML (gt/<name>.jpg, gt/page/<name>.xml)
        img = next((p for p in (x.with_suffix(".jpg"), x.parent.parent / f"{x.stem}.jpg") if p.exists()), None)
        if img is None:
            raise FileNotFoundError(f"no image for {x}")
        for f in (x, img):
            link = dest / f.name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(f)


@app.command()
def split(seed: int = 42):
    """Staten-Generaal: whole inventory numbers to test until there are 60 pages; Kolonien: 60 test pages."""
    xmls = sorted(SG_PAGES.glob("*.xml"))
    by_inv: dict[str, list[Path]] = {}
    for x in xmls:
        by_inv.setdefault(_inventory(x), []).append(x)
    invs = sorted(by_inv)
    random.Random(seed).shuffle(invs)
    test, train = [], []
    for inv in invs:
        (test if len(test) < TEST_PAGES else train).extend(by_inv[inv])
    _link(train, ROOT / SG / "train")
    _link(test, ROOT / SG / "test")
    kol = sorted(KOL_PAGES.glob("*.xml"))
    random.Random(seed).shuffle(kol)
    _link(kol[:TEST_PAGES], ROOT / KOL / "test")
    print(f"Staten-Generaal: {len(train)} train pages, {len(test)} test pages "
          f"({len({_inventory(x) for x in test})} inventory numbers, none in train); Kolonien: {TEST_PAGES} test pages")  # fmt: skip


def _xml_source(path: str, model: str) -> dict:
    src = {"source": "xml", "path": path, "unit": "page", "exclude_types": EXCLUDE, "max_image_size": 1536}
    return src


def _churro_nl(model: str, train_pages: int | None, test: bool) -> dict:
    files = churro_files("Dutch", "handwriting")
    src = {"source": "hub", "name": "stanford-oval/churro-dataset",
           "data_files": {"train": files["train"]} | ({"test": files["test"]} if test else {}),
           "train_split": "train", "response_column": "cleaned_transcription",
           "filters": [{"main_language": "Dutch", "document_type": "handwriting"}],
           "churro_output": "xml" if model == CHURRO3B else "text", "max_image_size": 1536}  # fmt: skip
    if test:
        src["test_split"] = "test"
    if train_pages:
        src["max_train_samples"] = train_pages
    return src


def make(run: str, test: str = "archive") -> dict:
    model, n, extra = RUNS[run]
    if test == "archive":
        archive = _xml_source(SG, model) | ({"max_train_samples": n, "subset_seed": 1} if n else {})
        data = ({"sources": [archive, _churro_nl(model, extra["churro"], test=False) | {"subset_seed": 1}]}
                if extra.get("churro") else archive)  # fmt: skip
    elif test == "kolonien":
        data = _xml_source(KOL, model)
    else:  # CHURRO's own Dutch handwriting dev + test pages
        data = _churro_nl(model, None, test=True)
    # image size and CHURRO output format are read from the top of `data:` only, not from inside a source
    for src in data.get("sources", []):
        for key in ("max_image_size", "churro_output"):
            if key in src:
                data[key] = src.pop(key)
    if model == CHURRO3B:
        data |= {"system_prompt": CHURRO_SYSTEM, "prompt": ""}
    else:
        data |= {"prompt": PAGE_PROMPT}
    is_8b = model == QWEN8B
    return {
        "model": {"name": model, "quantization": "none"} | ({"chat_template_kwargs": {"enable_thinking": False}} if is_8b else {}),
        "data": data,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05,
                 "target_modules": "preset:language+vision_mlp" if is_8b else
                 ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        "training": {"output_dir": f"experiments/runs/{NAME}/{run}", "num_train_epochs": 3,
                     "learning_rate": extra.get("lr", 1.0e-4), "lr_scheduler_type": "cosine", "warmup_steps": 0.05,
                     "logging_steps": 5, "save_strategy": "no", "dataloader_num_workers": 4,
                     "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8},
        # pages hold up to ~11,000 characters; loops are cut by the n-gram retry
        "predict": {"max_new_tokens": 4096, "retry_loops": {"no_repeat_ngram_size": 12}},
    }  # fmt: skip


def cfg_path(run: str, test: str = "archive") -> Path:
    return EXP / "configs" / NAME / (f"{run}.yaml" if test == "archive" else f"{run}__{test}.yaml")


@app.command()
def configs():
    n = 0
    for run in RUNS:
        for test in ("archive", *OTHER_TESTS):
            p = cfg_path(run, test)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(yaml.safe_dump(make(run, test), sort_keys=False, allow_unicode=True))
            n += 1
    print(f"Wrote {n} configs under {cfg_path(next(iter(RUNS))).parent}")


# measured on A100: seconds per page per epoch (Spanish CHURRO pages, Dutch pages are denser)
TRAIN_S = {QWEN8B: 1.5, CHURRO3B: 2.8}
PRED_MIN = {QWEN8B: 35, CHURRO3B: 50}  # 60 test pages; lightly trained models that loop take ~100 (use --pred-minutes)
CHURRO_TRAIN_S = 2.5  # CHURRO Dutch pages carry ~2x the text of a Staten-Generaal page


def _time(minutes: float) -> list[str]:
    if minutes <= 45:
        return ["--qos=gpu-test", "--time=01:00:00"]
    m = max(int(minutes * 1.5) + 10, 70)
    return [f"--time={m // 60:02d}:{m % 60:02d}:00"]


@app.command()
def submit(stage: int = typer.Option(1), other_tests: bool = typer.Option(False, help="B4: also test on Kolonien and CHURRO Dutch"),
           only: str = typer.Option("", help="comma-separated run names"),
           pred_minutes: float = typer.Option(0, help="override the expected prediction time (minutes)"),
           dry_run: bool = typer.Option(False)):  # fmt: skip
    queued = set(subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True).stdout.split())
    for run, (model, n, extra) in RUNS.items():
        if extra["stage"] != stage or (only and run not in only.split(",")):
            continue
        tests = ["archive", *OTHER_TESTS] if other_tests else ["archive"]
        adapter = f"experiments/runs/{NAME}/{run}/final"
        tid = None
        if n and not (ROOT / adapter).exists() and f"nl-{run}" not in queued:
            secs = 3 * (n * TRAIN_S[model] + extra.get("churro", 0) * CHURRO_TRAIN_S)
            tid = _sbatch(["--constraint=gpu80", f"--job-name=nl-{run}", "--gres=gpu:1",
                           *_time(secs / 60 + 10), "train.slurm", str(cfg_path(run).relative_to(ROOT))], dry_run)  # fmt: skip
        for test in tests:
            out = EXP / "predictions" / NAME / (run if test == "archive" else f"{run}__{test}")
            if out.with_suffix(".summary.json").exists() or f"nl-{run}-{test}" in queued:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            dep = [f"--dependency=afterok:{tid}"] if tid else []
            _sbatch(["--constraint=gpu80", f"--job-name=nl-{run}-{test}", "--gres=gpu:1", *_time(pred_minutes or PRED_MIN[model]), *dep,
                     "predict.slurm", str(cfg_path(run, test).relative_to(ROOT)),
                     *(["--adapter", adapter] if n else ["--no-adapter"]),
                     "--batch-size", "4", "--out", str(out.with_suffix(".jsonl").relative_to(ROOT))], dry_run)  # fmt: skip


def _records(f: Path) -> list[dict]:
    latest = {}
    for line in f.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["index"]] = r
    return [latest[i] for i in sorted(latest)]


@app.command()
def collect():
    from analysis import bag_of_words_errors, char_class_report
    from churro import to_text

    rows = []
    api = {f: "" for f in sorted((EXP / "predictions" / "api" / NAME).glob("*.jsonl"))}  # api_predict.py, same pages
    api |= {f: "kolonien" for f in sorted((EXP / "predictions" / "api" / "dutch_kolonien").glob("*.jsonl"))}
    for f in sorted((EXP / "predictions" / NAME).glob("*.jsonl")) + list(api):
        recs = _records(f)
        if not recs:  # still being written
            continue
        run, _, test = f.stem.partition("__")
        if f in api:
            run, test = f"api:{f.stem}", api[f]
        ref = sum(max(len(r["reference"]), 1) for r in recs)
        cers = sorted(r["cer"] for r in recs)
        rows.append({"run": run, "test": test or "staten-generaal", "pages": len(recs),
                     "cer": sum(r["cer"] * max(len(r["reference"]), 1) for r in recs) / ref,
                     "median_cer": cers[len(cers) // 2], "pages_over_0.5": sum(c > 0.5 for c in cers),
                     "bow_error": (lambda e: sum(x for x, _ in e) / max(sum(n for _, n in e), 1))(
                         [bag_of_words_errors(to_text(r["prediction"]), r["reference"]) for r in recs])}
                    | char_class_report(recs))  # fmt: skip
    out = EXP / "dutch_archive_results.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")
    for r in rows:
        print(f"  {r['run']:24} {r['test']:16} pages {r['pages']:3}  CER {r['cer']:.3f}  median {r['median_cer']:.3f}  "
              f">0.5: {r['pages_over_0.5']}  bag-of-words err {r['bow_error']:.3f}")


if __name__ == "__main__":
    app()
