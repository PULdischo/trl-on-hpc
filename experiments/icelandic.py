"""Case study A, phase 1: Old Norse / Icelandic manuscript lines (Bifrost, CC BY 4.0).

Data: zenodo 15366896, downloaded with `python fetch.py zenodo 15366896 data/bifrost`, then its
two folders renamed so data.py finds the splits:
    data/bifrost/bifrost_01/bifrost_01_data/train/{AM_242_alto, AM_334_alto}                       423 lines
    data/bifrost/bifrost_01/bifrost_01_data/test/{AM_242,AM_334}_indomain, {AM_132,AM_519}_outofdomain  449 lines
The test set has pages from the two training manuscripts (in-domain) and from two manuscripts
never trained on (out-of-domain); `collect` reports both.

    python experiments/icelandic.py configs
    python experiments/icelandic.py submit [--dry-run]
    python experiments/icelandic.py api            # frontier reference points (vis node)
    python experiments/icelandic.py collect        # -> experiments/icelandic_results.csv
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
import learning_curves  # noqa: E402
from learning_curves import EXP, ROOT, _sbatch  # noqa: E402

app = typer.Typer(add_completion=False, no_args_is_help=True)
NAME = "icelandic_lines"
BIFROST = "data/bifrost/bifrost_01/bifrost_01_data"
CREMMA = {"source": "xml", "path": "data/cremma-medieval/data", "unit": "line", "xml_exclude": ["*.chocomufin.xml"],
          "exclude_types": ["GraphicZone", "SealZone", "DigitizationArtefactZone", "StampZone", "MusicZone", "DamageZone"],
          "min_chars": 2, "eval_fraction": 0.0, "test_fraction": 0.0, "seed": 42}  # fmt: skip
# OICEN-HTR ground truth for AM 519 a 4to (CC BY-SA), images fetched with handrit.py.
# OICEN writes letter forms (ı ꞇ ſ ꝩ ꝺ) where Bifrost writes base letters: map them.
# Pages 13 and 14 are Bifrost's AM 519 test pages: never train on them.
OICEN519 = {"source": "xml", "path": "data/oicen/gt/AlexS", "unit": "line", "min_chars": 2,
            "xml_exclude": ["AlexS-013.xml", "AlexS-014.xml"],
            "char_map": {"ı": "i", "ꞇ": "t", "ſ": "s", "ꝩ": "v", "ꝺ": "d"},
            "eval_fraction": 0.0, "test_fraction": 0.0, "seed": 42}  # fmt: skip
OICEN519_LINES = 2363  # after the exclusions
# OICEN-HTR Codex Wormianus (AM 242 fol), aligned to handrit.is images with `handrit.py align`.
# Leave out images 22-23 (fol. 8r-8v, Bifrost's AM 242 test pages) and 15-18 (already in Bifrost's training set).
# CodWorm writes ſ and ꝺ where Bifrost writes s and d.
CODWORM = {"source": "xml", "path": "data/oicen/gt_aligned/CodWorm", "unit": "line", "min_chars": 2,
           "xml_exclude": ["0015.xml", "0016.xml", "0017.xml", "0018.xml", "0022.xml", "0023.xml"],
           "char_map": {"ſ": "s", "ꝺ": "d"}, "eval_fraction": 0.0, "test_fraction": 0.0, "seed": 42}  # fmt: skip
CODWORM_LINES = 3784
# OICEN-HTR Möðruvallabók (AM 132 fol) as a large test of a manuscript never trained on:
# a random 2,000 of its 10,562 aligned lines (pages are shuffled before lines are taken).
MB_TEST = {"source": "xml", "path": "data/oicen/gt_aligned/MB", "unit": "line", "min_chars": 2,
           "char_map": {"ı": "i", "ꞇ": "t", "ſ": "s", "ꝩ": "v", "ꝺ": "d"},
           "eval_fraction": 0.0, "test_fraction": 1.0, "seed": 42, "max_test_samples": 2000}  # fmt: skip
MB_RUNS = ["qwen3vl8b_n0", "qwen3vl8b_n423_oicen519", "qwen3vl8b_n423_oicen519_cw"]
MODELS = {"qwen3vl8b": "Qwen/Qwen3-VL-8B-Instruct", "qwen25vl3b": "Qwen/Qwen2.5-VL-3B-Instruct",
          "churro3b": "stanford-oval/churro-3B"}  # fmt: skip
CHURRO_SYSTEM = "Transcribe the entirety of this historical document to XML format."
# run name -> (model key, Bifrost training lines, seed, extra settings)
RUNS = {
    "qwen3vl8b_n0": ("qwen3vl8b", 0, 1, {}),
    "qwen25vl3b_n0": ("qwen25vl3b", 0, 1, {}),
    "churro3b_n0": ("churro3b", 0, 1, {}),
    **{f"qwen3vl8b_n{n}_s{s}": ("qwen3vl8b", n, s, {}) for n in (100, 200) for s in (1, 2, 3)},
    "qwen3vl8b_n423_s1": ("qwen3vl8b", 423, 1, {}),
    "qwen3vl8b_n423_e6": ("qwen3vl8b", 423, 1, {"epochs": 6}),  # small data: do more passes help?
    "qwen3vl8b_n423_e8": ("qwen3vl8b", 423, 1, {"epochs": 8}),  # where does the epoch gain stop?
    "qwen3vl8b_n423_e10": ("qwen3vl8b", 423, 1, {"epochs": 10}),
    # transfer from medieval French/Latin lines (CREMMA): abbreviation system, script
    "qwen3vl8b_cremma1000_only": ("qwen3vl8b", 0, 1, {"cremma": 1000}),
    "qwen3vl8b_cremma1000_n423": ("qwen3vl8b", 423, 1, {"cremma": 1000}),
    # phase 2: ~2,400 more lines from other pages of AM 519 (one of the two test-only manuscripts)
    "qwen3vl8b_n423_oicen519": ("qwen3vl8b", 423, 1, {"oicen519": True}),
    # phase 3: + ~3,800 lines of Codex Wormianus (AM 242 fol, a Bifrost training manuscript)
    "qwen3vl8b_n423_oicen519_cw": ("qwen3vl8b", 423, 1, {"oicen519": True, "codworm": True}),
}
API_MODELS = ["claude-opus-5-5", "gpt-6.2-sol", "gemini-3.1-pro-preview"]


def make(run: str) -> dict:
    key, n, seed, extra = RUNS[run]
    bifrost = {"source": "xml", "path": BIFROST, "unit": "line", "min_chars": 2, "subset_seed": seed}
    if n:
        bifrost["max_train_samples"] = n
    cremma = extra.get("cremma")
    if extra.get("oicen519"):
        data = {"sources": [bifrost, OICEN519] + ([CODWORM] if extra.get("codworm") else [])}
    elif cremma:
        if not n:  # no Bifrost training lines: read only its test folder, all of it as the test split
            bifrost = {"source": "xml", "path": f"{BIFROST}/test", "unit": "line", "min_chars": 2,
                       "eval_fraction": 0.0, "test_fraction": 1.0}  # fmt: skip
        data = {"sources": [bifrost, CREMMA | {"max_train_samples": cremma, "subset_seed": seed}]}
    else:
        data = bifrost
    if key == "churro3b":
        data |= {"system_prompt": CHURRO_SYSTEM, "prompt": ""}
    trains = bool(n or cremma or extra.get("oicen519"))
    cfg = {
        "model": {"name": MODELS[key], "quantization": "none"},
        "data": data,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05,
                 "target_modules": "preset:language+vision_mlp" if key == "qwen3vl8b" else
                 ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        "training": {"output_dir": f"experiments/runs/{NAME}/{run}", "num_train_epochs": extra.get("epochs", 3),
                     "learning_rate": 1.0e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0.05,
                     "logging_steps": 5, "save_strategy": "no", "dataloader_num_workers": 4,
                     "per_device_train_batch_size": 8, "gradient_accumulation_steps": 2},
        "predict": {"max_new_tokens": 512 if key == "churro3b" else 128},
        "_trains": trains,
    }  # fmt: skip
    if key == "churro3b":
        cfg["data"]["churro_output"] = "xml"
    return cfg


def cfg_path(run: str) -> Path:
    return EXP / "configs" / NAME / f"{run}.yaml"


@app.command()
def mbtest(after: str = typer.Option("", help="job id of a training job to wait for"), dry_run: bool = typer.Option(False)):
    """Score MB_RUNS on 2,000 lines of Möðruvallabók (AM 132 fol), a manuscript none of them trained on."""
    queued = set(subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True).stdout.split())
    for run in MB_RUNS:
        cfg = make(run)
        trains = cfg.pop("_trains")
        cfg["data"] = dict(MB_TEST)
        p = EXP / "configs" / NAME / f"{run}__mb.yaml"
        p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        out = f"experiments/predictions/{NAME}/{run}__mb.jsonl"
        adapter_dir = ROOT / f"experiments/runs/{NAME}/{run}/final"
        if (ROOT / out).with_suffix(".summary.json").exists() or f"is-{run}-mb" in queued:
            continue
        dep = [f"--dependency=afterok:{after}"] if trains and not adapter_dir.exists() and after else []
        if trains and not adapter_dir.exists() and not dep:
            print(f"  skip {run}: not trained yet (pass --after <train job id>)")
            continue
        _sbatch(["--constraint=gpu80", f"--job-name=is-{run}-mb", "--gres=gpu:1", "--time=01:30:00", *dep, "predict.slurm",
                 str(p.relative_to(ROOT)), *(["--adapter", str(adapter_dir.relative_to(ROOT))] if trains else ["--no-adapter"]),
                 "--batch-size", "32", "--out", out], dry_run)  # fmt: skip


@app.command()
def configs():
    for run in RUNS:
        p = cfg_path(run)
        p.parent.mkdir(parents=True, exist_ok=True)
        cfg = make(run)
        cfg.pop("_trains")
        p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(f"Wrote {len(RUNS)} configs under {cfg_path(next(iter(RUNS))).parent}")


@app.command()
def submit(dry_run: bool = typer.Option(False)):
    lines = subprocess.run(["squeue", "--me", "-h", "-o", "%j %q"], capture_output=True, text=True).stdout.splitlines()
    queued = {ln.split()[0] for ln in lines}
    learning_curves._gpu_test_used = sum(ln.endswith(" gpu-test") for ln in lines)
    for run in RUNS:
        out = f"experiments/predictions/{NAME}/{run}.jsonl"
        job = f"is-{run}"
        if (ROOT / out).with_suffix(".summary.json").exists() or job in queued:
            continue
        (ROOT / out).parent.mkdir(parents=True, exist_ok=True)
        common = ["--constraint=gpu80", f"--job-name={job}", "--gres=gpu:1"]
        dep = []
        if make(run)["_trains"]:
            # Bifrost pages are ~4,500 px wide and line crops are not downscaled: ~1.4 s per line per epoch
            _, n, _, extra = RUNS[run]
            # OICEN crops are ~2,000 px wide, not ~4,500: assume ~0.4 of a Bifrost line's time
            lines = n + extra.get("cremma", 0) * 0.15 + (OICEN519_LINES * 0.4 if extra.get("oicen519") else 0)
            lines += CODWORM_LINES * 1.1 if extra.get("codworm") else 0  # full-resolution crops of 8,000-px scans
            minutes = lines * extra.get("epochs", 3) * 1.4 / 60 + 10
            lane = ["--qos=gpu-test", "--time=01:00:00"] if minutes <= 45 else [f"--time={int(minutes * 1.5) // 60:02d}:{int(minutes * 1.5) % 60:02d}:00"]
            tid = _sbatch([*common, *lane, "train.slurm", str(cfg_path(run).relative_to(ROOT))], dry_run)
            dep = [f"--dependency=afterok:{tid}"]
            adapter = ["--adapter", f"experiments/runs/{NAME}/{run}/final"]
        else:
            adapter = ["--no-adapter"]
        _sbatch([*common, "--qos=gpu-test", "--time=01:00:00", *dep, "predict.slurm",
                 str(cfg_path(run).relative_to(ROOT)), *adapter, "--batch-size", "32", "--out", out], dry_run)  # fmt: skip


@app.command()
def api(workers: int = typer.Option(3)):
    """Frontier models, zero-shot and with 3 training lines as examples, on all 449 test lines."""
    cfg = cfg_path("qwen3vl8b_n0")
    models = [a for m in API_MODELS for a in ("--model", m)]
    for k in ("0", "3"):
        subprocess.run([sys.executable, "api_predict.py", str(cfg), *models, "--shots", k,
                        "--workers", str(workers), "--out", str(EXP / "predictions" / "api_icelandic")],
                       cwd=ROOT, check=True)  # fmt: skip


def _records(f: Path) -> list[dict]:
    latest = {}
    for line in f.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["index"]] = r
    return [latest[i] for i in sorted(latest)]


@app.command()
def collect():
    from analysis import char_class_report, test_sources

    # each run's own config: combined-source configs shuffle the test split, so indices differ per run
    files = [(run, EXP / "predictions" / NAME / f"{run}.jsonl", cfg_path(run)) for run in RUNS]
    files += [(f"api:{f.stem}", f, cfg_path("qwen3vl8b_n0"))
              for f in sorted((EXP / "predictions" / "api_icelandic" / NAME).glob("*.jsonl"))]
    rows, cache = [], {}
    for run, f, cfg in files:
        if not f.exists():
            continue
        if cfg not in cache:
            cache[cfg] = test_sources(cfg)  # index -> source XML (path contains the manuscript folder)
        sources = cache[cfg]
        recs = _records(f)
        row = {"run": run, "examples": len(recs)}
        parts = (("all", lambda s: True), ("in", lambda s: "indomain" in s), ("out", lambda s: "outofdomain" in s),
                 ("am132", lambda s: "AM_132" in s), ("am519", lambda s: "AM_519" in s))
        for part, keep in parts:
            sel = [r for r in recs if keep(sources[r["index"]])]
            ref = sum(max(len(r["reference"]), 1) for r in sel)
            row[f"cer_{part}"] = sum(r["cer"] * max(len(r["reference"]), 1) for r in sel) / ref if ref else None
            row[f"median_{part}"] = sorted(r["cer"] for r in sel)[len(sel) // 2] if sel else None
        row |= char_class_report(recs)
        rows.append(row)
    out = EXP / "icelandic_results.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")
    for r in rows:
        print(f"  {r['run']:42} CER all {r['cer_all']:.3f} | in {r['cer_in']:.3f} | out {r['cer_out']:.3f} | "
              f"AM132 {r['cer_am132']:.3f} | AM519 {r['cer_am519']:.3f} | median {r['median_all']:.3f} | special-char err {r.get('err_special', float('nan')):.2f} "
              f"| normalised {r.get('normalised', float('nan')):.2f}")


if __name__ == "__main__":
    app()
