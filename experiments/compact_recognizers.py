"""Experiment 6: a compact line recognizer (kraken, PP-OCRv6) vs fine-tuned VLMs, on the same lines.

Tests the first step of the workflow in Kiessling's PP-OCRv6 paper: try a small CTC recognizer first, use a
VLM where it is needed. Both recognizers are trained with kraken 7 (`ketos train --arch vgsl|ppocrv6`), from
scratch, on exactly the line crops and texts the VLM adapters were trained on (exported through data.py, so
the split, the crops and the text normalisation are the same), and scored with the same CER as predict.py.

kraken lives in its own venv (KRAKEN_VENV) so its torch does not touch the project's.

    python experiments/compact_recognizers.py export      # CPU job: line images + .gt.txt under data/kraken/
    python experiments/compact_recognizers.py submit      # GPU jobs: train, then transcribe the test lines
    python experiments/compact_recognizers.py score       # -> experiments/compact_recognizers.csv

    # inside a job, with the kraken venv:
    python experiments/compact_recognizers.py predict MODEL_DIR SET OUT.jsonl
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KRAKEN_VENV = Path("/scratch/gpfs/MM4/apjanco/.venvs/kraken")
DATA = ROOT / "data" / "kraken"
RUNS = ROOT / "experiments" / "runs" / "kraken"
PRED = ROOT / "experiments" / "predictions" / "kraken"
CSV = ROOT / "experiments" / "compact_recognizers.csv"
VAL_FRACTION, SEED = 0.05, 0

# set name -> (the VLM config whose training and test lines we reuse, VLM predictions on its test split)
SETS = {
    "cremma": ("experiments/configs/cremma_lines/n10000_s1.yaml",
               {"Qwen2.5-VL-3B + 10,000 lines": "experiments/predictions/cremma_lines/n10000_s1.jsonl",
                "Qwen3-VL-8B + 10,000 lines": "experiments/predictions/vision_default/cremma_n10000_F.jsonl",
                "Qwen2.5-VL-3B, untrained": "experiments/predictions/cremma_lines/n0_s1.jsonl"}),
    "oldnorse": ("experiments/configs/icelandic_lines/qwen3vl8b_n423_oicen519_cw.yaml",
                 {"Qwen3-VL-8B + 423 Bifrost + OICEN lines":
                  "experiments/predictions/icelandic_lines/qwen3vl8b_n423_oicen519_cw.jsonl"}),
}
ARCHS = {  # name -> ketos train options
    "vgsl": ["--arch", "vgsl", "-B", "16"],
    "ppocrv6_small": ["--arch", "ppocrv6", "--variant", "small", "-B", "16"],
}

app = typer.Typer(add_completion=False)


@app.command()
def export(local: bool = typer.Option(False), only: str = typer.Option("", help="one set name")):
    """Write each set's train / validation / test lines as image + .gt.txt pairs (public data)."""
    if not local:
        subprocess.run(["sbatch", f"--chdir={ROOT}", "--job-name=k6-export", "--cpus-per-task=4", "--mem=32G",
                        "--time=04:00:00", "--output=logs/%x-%j.out", "--wrap",
                        "source .venv/bin/activate && python experiments/compact_recognizers.py export --local"
                        + (f" --only {only}" if only else "")],
                       check=True)
        return
    from common import load_config
    from data import Formatter, load_splits

    for name, (cfg_path, _) in SETS.items():
        if (only and name != only) or (DATA / name / "test.txt").exists():  # done sets are skipped
            continue
        data_cfg = load_config(ROOT / cfg_path)["data"]
        splits = load_splits(data_cfg)
        fmt = Formatter(data_cfg)
        train = list(splits["train"])
        random.Random(SEED).shuffle(train)
        n_val = max(1, int(len(train) * VAL_FRACTION))
        parts = {"val": train[:n_val], "train": train[n_val:], "test": list(splits["test"])}
        for part, rows in parts.items():
            out = DATA / name / part
            out.mkdir(parents=True, exist_ok=True)
            paths = []
            for i, r in enumerate(rows):
                p = out / f"{i:05d}.png"
                fmt.image(r).convert("RGB").save(p)
                p.with_suffix(".gt.txt").write_text(fmt.response_text(r).strip() + "\n")
                paths.append(str(p))
            (DATA / name / f"{part}.txt").write_text("\n".join(paths) + "\n")
            print(f"{name} {part}: {len(rows)} lines")


@app.command()
def submit(only: str = typer.Option("", help="one set name")):
    py = KRAKEN_VENV / "bin" / "python"
    ketos = KRAKEN_VENV / "bin" / "ketos"
    for name in SETS:
        if only and name != only:
            continue
        for arch, opts in ARCHS.items():
            out = RUNS / f"{name}_{arch}"
            train = (f"{ketos} -d cuda:0 --workers 4 --precision bf16-mixed train -f path "
                     f"-t {DATA / name / 'train.txt'} -e {DATA / name / 'val.txt'} -o {out} -q early "
                     f"--min-epochs 20 --lag 10 -u NFC {' '.join(opts)}")
            pred = f"{py} experiments/compact_recognizers.py predict {out} {name} {PRED / f'{name}_{arch}.jsonl'}"
            subprocess.run(["sbatch", f"--chdir={ROOT}", f"--job-name=k6-{name}-{arch}", "--gres=gpu:1",
                            "--mem=32G", "--cpus-per-task=6", "--time=08:00:00", "--output=logs/%x-%j.out",
                            "--wrap", f"export UV_CACHE_DIR=/scratch/gpfs/MM4/apjanco/.cache/uv; mkdir -p {PRED} "
                            f"&& {train} && {pred}"], check=True)


def _best_model(model_dir: Path) -> Path:
    for pattern in ("*best*.safetensors", "*best*.mlmodel", "*best*", "*.safetensors", "*.mlmodel"):
        found = sorted(model_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
        found = [p for p in found if p.is_file() and p.suffix in (".safetensors", ".mlmodel")]
        if found:
            return found[-1]
    raise FileNotFoundError(f"no model in {model_dir}")


@app.command()
def predict(model_dir: Path, set_name: str, out: Path, accelerator: str = "gpu"):
    """Transcribe the test lines (run with the kraken venv). Each line image is one bbox line."""
    import unicodedata

    from kraken.configs import RecognitionInferenceConfig
    from kraken.containers import BBoxLine, Segmentation
    from kraken.tasks import RecognitionTaskModel
    from PIL import Image

    model_path = _best_model(model_dir)
    net = RecognitionTaskModel.load_model(model_path)
    cfg = RecognitionInferenceConfig(accelerator=accelerator, device="auto")
    paths = (DATA / set_name / "test.txt").read_text().split()
    start = time.time()
    with out.open("w") as f:
        for i, p in enumerate(paths):
            im = Image.open(p)
            seg = Segmentation(type="bbox", imagename=p, text_direction="horizontal-lr", script_detection=False,
                               lines=[BBoxLine(id=f"l{i}", bbox=(0, 0, im.width, im.height))])
            pred = "".join(rec.prediction for rec in net.predict(im, seg, cfg))
            ref = Path(p).with_suffix(".gt.txt").read_text().strip()
            f.write(json.dumps({"index": i, "prediction": unicodedata.normalize("NFC", pred),
                                "reference": unicodedata.normalize("NFC", ref)}, ensure_ascii=False) + "\n")
    secs = time.time() - start
    (out.with_suffix(".time.json")).write_text(json.dumps({"model": str(model_path), "lines": len(paths),
                                                           "seconds": round(secs, 1)}) + "\n")
    print(f"{len(paths)} lines in {secs:.0f} s with {model_path}")


@app.command()
def score():
    import csv
    import unicodedata

    from predict import cer

    def corpus(recs):
        refs = [max(len(r["reference"]), 1) for r in recs]
        cs = [cer(r["prediction"], r["reference"]) for r in recs]
        return sum(c * n for c, n in zip(cs, refs)) / sum(refs), sorted(cs)[len(cs) // 2]

    rows = []
    for name, (_, vlm) in SETS.items():
        n_test = len((DATA / name / "test.txt").read_text().split())
        n_train = len((DATA / name / "train.txt").read_text().split())
        for arch in ARCHS:
            f = PRED / f"{name}_{arch}.jsonl"
            if f.exists():
                recs = [json.loads(l) for l in f.open()]
                c, med = corpus(recs)
                t = json.loads(f.with_suffix(".time.json").read_text())
                rows.append({"set": name, "system": f"kraken {arch}, from scratch", "train_lines": n_train,
                             "test_lines": len(recs), "cer": round(c, 4), "cer_median": round(med, 4),
                             "lines_per_second": round(t["lines"] / t["seconds"], 1)})
        for label, path in vlm.items():
            p = ROOT / path
            if not p.exists():
                continue
            recs = [json.loads(l) for l in p.open()]
            for r in recs:
                r["prediction"] = unicodedata.normalize("NFC", r["prediction"])
                r["reference"] = unicodedata.normalize("NFC", r["reference"])
            summ = p.with_name(p.name.replace(".jsonl", ".summary.json"))
            secs = json.loads(summ.read_text()).get("seconds") if summ.exists() else None
            c, med = corpus(recs)
            rows.append({"set": name, "system": label, "train_lines": "", "test_lines": len(recs),
                         "cer": round(c, 4), "cer_median": round(med, 4),
                         "lines_per_second": round(len(recs) / secs, 1) if secs else ""})
        if not any(r["set"] == name for r in rows):
            print(f"{name}: nothing to score ({n_test} test lines)")
    with CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    app()
