"""Experiment V2: the whole vision tower (F) instead of the default vision MLP layers (D) on page sets.

Copies four existing default-arm page runs, changing only lora.target_modules (and where the
adapter and predictions go), then trains and predicts in one job each. The D numbers are the
original runs' predictions. Line-level V1 lives in case_c.py (arms D and VL, seeds 1-3).

    python experiments/vision_default.py configs
    python experiments/vision_default.py submit [--dry-run]
    python experiments/vision_default.py collect

Seeds 2 and 3 (both arms) for sets listed in SEEDED, where one seed was not enough:
a different training subset (subset_seed) and training seed. Names get _s2 / _s3.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import typer
import yaml

app = typer.Typer(add_completion=False)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
NAME = "vision_default"
F = "preset:language+vision"
ARMS = {"D": "preset:language+vision_mlp", "F": F}
SEEDED = ["es_handwriting_n100"]  # F was worse here on seed 1, through runaway pages

# set: (default config, default predictions, job minutes: train + predict as measured, x1.5)
SETS = {
    "es_handwriting_n100": ("configs/size/es_handwriting/qwen3vl8b_n100_s1.yaml",
                            "predictions/size/es_handwriting/qwen3vl8b_n100_s1.jsonl", 90),
    "en_print_n50": ("configs/size/en_print/qwen3vl8b_n50_s1.yaml",
                     "predictions/size/en_print/qwen3vl8b_n50_s1.jsonl", 80),
    "dutch_archive_n500": ("configs/dutch_archive/qwen3vl8b_n500.yaml",
                           "predictions/dutch_archive/qwen3vl8b_n500.jsonl", 150),
    "icelandic_print_all": ("configs/icelandic_print/qwen3vl8b_all.yaml",
                            "predictions/icelandic_print/qwen3vl8b_all.jsonl", 60),
}  # fmt: skip


def run(s: str, arm: str = "F", seed: int = 1) -> str:
    return f"{s}_{arm}" + (f"_s{seed}" if seed > 1 else "")


def cfg_path(s: str, arm: str = "F", seed: int = 1) -> Path:
    return EXP / "configs" / NAME / f"{run(s, arm, seed)}.yaml"


def pred_path(s: str, arm: str = "F", seed: int = 1) -> Path:
    return EXP / "predictions" / NAME / f"{run(s, arm, seed)}.jsonl"


def runs():
    """(set, arm, seed) for every run this script trains (D seed 1 is the original run)."""
    out = [(s, "F", 1) for s in SETS]
    out += [(s, a, sd) for s in SEEDED for sd in (2, 3) for a in ARMS]
    return out


@app.command()
def configs():
    for s, arm, seed in runs():
        src = SETS[s][0]
        cfg = yaml.safe_load((EXP / src).read_text())
        cfg["lora"]["target_modules"] = ARMS[arm]
        cfg["training"]["output_dir"] = f"experiments/runs/{NAME}/{run(s, arm, seed)}"
        note = "the whole vision tower in the LoRA targets" if arm == "F" else "the default LoRA targets"
        if seed > 1:
            cfg["data"]["subset_seed"] = seed
            cfg["training"]["seed"] = seed
            note += f", seed {seed}"
        p = cfg_path(s, arm, seed)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {src} with {note} (Experiment V2)\n" + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(f"Wrote {len(runs())} configs under {cfg_path('x').parent}")


@app.command()
def submit(dry_run: bool = typer.Option(False)):
    queued = set(subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True).stdout.split())
    for s, arm, seed in runs():
        minutes = SETS[s][2]
        out, job = pred_path(s, arm, seed), f"vd-{run(s, arm, seed)}"
        if out.with_suffix(".summary.json").exists() or job in queued:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        args = ["--constraint=gpu80", f"--job-name={job}", "--gres=gpu:1", f"--time={minutes // 60:02d}:{minutes % 60:02d}:00",
                "experiments/train_predict.slurm", str(cfg_path(s, arm, seed).relative_to(ROOT)),
                f"experiments/runs/{NAME}/{run(s, arm, seed)}/final", "4",
                str(cfg_path(s, arm, seed).relative_to(ROOT)), str(out.relative_to(ROOT))]
        if dry_run:
            print("  sbatch " + " ".join(args))
        else:
            r = subprocess.run(["sbatch", "--parsable", *args], cwd=ROOT, capture_output=True, text=True, check=True)
            print(f"  {job}: {r.stdout.strip()}")


def _score(f: Path) -> dict | None:
    from analysis import bag_of_words_errors
    from churro import to_text

    if not f.exists() or not f.stat().st_size:
        return None
    recs = {}
    for line in f.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["index"]] = r
    recs = list(recs.values())
    ref = sum(max(len(r["reference"]), 1) for r in recs)
    cers = sorted(r["cer"] for r in recs)
    bow = [bag_of_words_errors(to_text(r["prediction"]), r["reference"]) for r in recs]
    return {"pages": len(recs), "cer": sum(r["cer"] * max(len(r["reference"]), 1) for r in recs) / ref,
            "median_cer": cers[len(cers) // 2], "bow_error": sum(e for e, _ in bow) / max(sum(n for _, n in bow), 1)}  # fmt: skip


@app.command()
def collect():
    rows = []
    for s, (_, default_pred, _) in SETS.items():
        for arm, seed, f in [("D", 1, EXP / default_pred), ("F", 1, pred_path(s)),
                             *[(a, sd, pred_path(s, a, sd)) for sd in (2, 3) for a in ARMS]]:
            sc = _score(f)
            if sc:
                rows.append({"set": s, "arm": arm, "seed": seed} | sc)
    out = EXP / f"{NAME}_results.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")
    for r in rows:
        print(f"  {r['set']:22} {r['arm']} s{r['seed']}  pages {r['pages']:3}  CER {r['cer']:.3f}  median {r['median_cer']:.3f}  words {r['bow_error']:.3f}")


if __name__ == "__main__":
    app()
