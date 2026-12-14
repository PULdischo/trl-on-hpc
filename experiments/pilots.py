"""Pilot case studies for material types the docs did not yet test (docs/use-cases.yml).

Each pilot compares, on one test set:
  n0        Qwen3-VL-8B, untrained
  churro3b  CHURRO-3B, untrained (pilots on CHURRO-DS or page-level print only)
  n<N>      Qwen3-VL-8B fine-tuned on N training examples (default preset, 3 epochs, seed 1)

    python experiments/pilots.py configs [PILOT ...]
    python experiments/pilots.py submit [PILOT ...] [--dry-run]
    python experiments/pilots.py collect

Data rights: CHURRO-DS is licensed for research use, and IRHAS is CC BY-NC-SA (non-commercial).
Both are used here for research only.
"""

from __future__ import annotations

import copy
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
NAME = "pilots"
PAGE_PROMPT = "Transcribe all the text on this page, line by line. Keep the original spelling and abbreviations."

# pilot: base config (from find_data.py or written by hand), training sizes, use case, minutes per
# 100 training examples (3 epochs) and per test example, max_new_tokens
PILOTS = {
    "zh_handwriting": dict(base="zh_base.yaml", sizes=[100, 500], use_case="M8", train_min=12, test_s=40,
                           max_new_tokens=2048, churro=True),
    "ar_handwriting": dict(base="ar_base.yaml", sizes=[100, 500], use_case="M4", train_min=12, test_s=40,
                           max_new_tokens=3072, churro=True),
    # English cursive, 1876-1919 (letters, a ship's logbook): a language the big models know well
    "en_cursive": dict(base="en_base.yaml", sizes=[100, 500], use_case="M3", train_min=12, test_s=40,
                       max_new_tokens=3072, churro=True),
    "syr_columns": dict(base="syr_base.yaml", sizes=[100, 400], use_case="M4", train_min=8, test_s=40,
                        max_new_tokens=2048),
    # Newspapers (corrected NewsEye OCR set): a whole page (median 21,500 characters) against its regions, same 21 pages
    "news_pages": dict(base="news_pages_base.yaml", sizes=[], use_case="M7", train_min=0, test_s=200,
                       max_new_tokens=8192),
    "news_regions": dict(base="news_regions_base.yaml", sizes=[500, 3000], use_case="M7", train_min=3, test_s=1.5,
                         max_new_tokens=1024, join_pages=True, extra=["paddleocr"]),
    # Printed Arabic book pages (Misraj-DocOCR), trained on other pages of the same benchmark
    "ar_print": dict(base="ar_print_base.yaml", sizes=[50, 127], use_case="M6", train_min=12, test_s=40,
                     max_new_tokens=4096, churro=True, extra=["paddleocr"]),
    # Aljamiado lines, tested on manuscripts never trained on
    "aljamiado_lines": dict(base="aljamiado_base.yaml", sizes=[1000, 8000], use_case="M5", train_min=1.2,
                            test_s=0.4, max_new_tokens=256),
}  # fmt: skip


def run_name(pilot: str, arm: str) -> str:
    return f"{pilot}__{arm}"


def cfg_path(pilot: str, arm: str) -> Path:
    return EXP / "configs" / NAME / f"{run_name(pilot, arm)}.yaml"


def pred_path(pilot: str, arm: str) -> Path:
    return EXP / "predictions" / NAME / f"{run_name(pilot, arm)}.jsonl"


def adapter_path(pilot: str, arm: str) -> Path:
    return EXP / "runs" / NAME / run_name(pilot, arm) / "final"


def arms(pilot: str) -> list[str]:
    p = PILOTS[pilot]
    return ["n0"] + (["churro3b"] if p.get("churro") else []) + p.get("extra", []) + [f"n{n}" for n in p["sizes"]]


def _churro_test_on_dev_and_test(data: dict) -> None:
    """CHURRO-DS has only 4-6 test pages per collection: score on dev and test together."""
    for src in data.get("sources", [data]):
        files = src.get("data_files", {})
        if "dev" in files:
            files["test"] = sorted(set(files.get("test", [])) | set(files.pop("dev")))
            src.pop("eval_split", None)


def make(pilot: str, arm: str) -> Path:
    p = PILOTS[pilot]
    cfg = yaml.safe_load((EXP / "configs" / NAME / p["base"]).read_text())
    cfg = copy.deepcopy(cfg)
    data = cfg["data"]
    if p.get("churro") or any(s.get("name") == "stanford-oval/churro-dataset" for s in data.get("sources", [])):
        _churro_test_on_dev_and_test(data)
    data.pop("max_eval_samples", None)
    data["subset_seed"] = 1
    cfg["model"]["name"] = "Qwen/Qwen3-VL-8B-Instruct"
    cfg["model"]["chat_template_kwargs"] = {"enable_thinking": False}
    cfg["predict"] = {"max_new_tokens": p["max_new_tokens"], "quantization": "none", "unicode_normalize": "NFC",
                      "retry_loops": {"no_repeat_ngram_size": 12}}  # fmt: skip
    if arm == "churro3b":
        cfg["model"]["name"] = "stanford-oval/churro-3B"
        cfg["model"].pop("chat_template_kwargs", None)
        data.update(system_prompt="Transcribe the entirety of this historical document to XML format.",
                    prompt="", churro_output="xml")  # fmt: skip
        cfg["predict"]["max_new_tokens"] = 2 * p["max_new_tokens"]  # XML tags take room
        cfg["predict"].pop("retry_loops")  # its tags repeat legitimately
    elif arm == "paddleocr":  # PaddleOCR-VL-1.8 (0.9B), untrained: an OCR model for single page elements
        cfg["model"]["name"] = "PaddlePaddle/PaddleOCR-VL-1.8"
        cfg["model"].pop("chat_template_kwargs", None)
        data["prompt"] = "OCR:"  # its task prompt for text, from the model card
    elif arm != "n0":
        data["max_train_samples"] = int(arm[1:])
    cfg["training"] = {
        "output_dir": str(adapter_path(pilot, arm).parent.relative_to(ROOT)),
        "num_train_epochs": 3, "learning_rate": 1e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0.05,
        "logging_steps": 5, "save_strategy": "no", "dataloader_num_workers": 4,
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8, "seed": 1,
    }  # fmt: skip
    cfg["lora"] = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "preset:language+vision"}
    out = cfg_path(pilot, arm)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# Written by experiments/pilots.py ({p['use_case']}); edit the script, not this file.\n"
                   + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))  # fmt: skip
    return out


def _selected(names: list[str] | None) -> list[str]:
    bad = set(names or []) - set(PILOTS)
    if bad:
        raise typer.BadParameter(f"Unknown pilot(s) {sorted(bad)}; known: {sorted(PILOTS)}")
    return names or list(PILOTS)


@app.command()
def configs(pilots: list[str] = typer.Argument(None)):
    for pilot in _selected(pilots):
        for arm in arms(pilot):
            print(make(pilot, arm).relative_to(ROOT))


def _n_test(pilot: str) -> int:
    from common import go_offline, load_config
    from data import load_splits

    go_offline()
    cfg = load_config(cfg_path(pilot, "n0"))
    return len(load_splits(cfg["data"])[cfg["data"].get("test_split", "test")])


@app.command()
def submit(pilots: list[str] = typer.Argument(None), dry_run: bool = typer.Option(False)):
    queued = set(subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True).stdout.split())
    for pilot in _selected(pilots):
        p, n_test = PILOTS[pilot], _n_test(pilot)
        for arm in arms(pilot):
            job, cfg, pred = run_name(pilot, arm), cfg_path(pilot, arm), pred_path(pilot, arm)
            if job in queued or pred.with_suffix(".summary.json").exists():
                continue
            pred.parent.mkdir(parents=True, exist_ok=True)
            test_min = n_test * p["test_s"] * (2 if arm == "churro3b" else 1) / 60
            train_min = 0 if arm in ("n0", "churro3b", "paddleocr") else int(arm[1:]) / 100 * p["train_min"]
            minutes = int(1.5 * (train_min + test_min) + 10)
            time = f"{minutes // 60:02d}:{minutes % 60:02d}:00"
            if arm in ("n0", "churro3b", "paddleocr"):
                args = [f"--job-name={job}", f"--time={time}", "--constraint=gpu80", "predict.slurm", str(cfg),
                        "--no-adapter", "--batch-size", "4", "--out", str(pred)]  # fmt: skip
            else:
                args = [f"--job-name={job}", f"--time={time}", "--constraint=gpu80", "experiments/train_predict.slurm",
                        str(cfg), str(adapter_path(pilot, arm)), "4", str(cfg), str(pred)]  # fmt: skip
            if dry_run:
                print("  sbatch " + " ".join(args))
            else:
                r = subprocess.run(["sbatch", "--parsable", *args], cwd=ROOT, capture_output=True, text=True, check=True)
                print(f"  {job}: {r.stdout.strip()} ({time})")


def _records(f: Path) -> list[dict]:
    latest = {}
    for line in f.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["index"]] = r
    return [latest[i] for i in sorted(latest)]


def _collections(pilot: str) -> list[str]:
    """Collection of each test example (CHURRO-DS dataset_id), in prediction order."""
    from common import go_offline, load_config
    from data import load_splits

    go_offline()
    cfg = load_config(cfg_path(pilot, "n0"))
    test = load_splits(cfg["data"])[cfg["data"].get("test_split", "test")]
    return [str(row.get("dataset_id") or "") for row in test]


MOJIBAKE = {c.encode("utf-8").decode("latin-1"): c for c in "—•■„™€–’“”‘…"}  # UTF-8 read as Latin-1


def _repair(recs: list[dict]) -> list[dict]:
    """Rescore after repairing double-encoded characters (12 NewsEye source files have them)."""
    from churro import to_text
    from predict import cer

    out = []
    for r in recs:
        pred, ref = to_text(r["prediction"]), r["reference"]
        for bad, good in MOJIBAKE.items():
            pred, ref = pred.replace(bad, good), ref.replace(bad, good)
        out.append(r | {"prediction": pred, "reference": ref, "cer": cer(pred, ref, "NFC")})
    return out


def _joined(pilot: str, arm: str, recs: list[dict]) -> dict:
    from analysis import test_sources
    from predict import cer

    pages: dict[str, tuple[list, list]] = {}
    for r, src in zip(recs, test_sources(cfg_path(pilot, "n0"))):
        pred, ref = pages.setdefault(src.split("#")[0], ([], []))
        pred.append(r["prediction"])
        ref.append(r["reference"])
    pairs = [("\n".join(p), "\n".join(r)) for p, r in pages.values()]
    ref = sum(len(r) for _, r in pairs)
    cers = sorted(cer(p, r) for p, r in pairs)
    return {"pilot": pilot, "use_case": PILOTS[pilot]["use_case"], "arm": f"{arm}+joined", "examples": len(pairs),
            "cer": sum(cer(p, r) * len(r) for p, r in pairs) / ref, "median_cer": cers[len(cers) // 2],
            "over_0.5": sum(c > 0.5 for c in cers)}  # fmt: skip


@app.command()
def collect():
    from collections import Counter

    from analysis import char_class_report

    rows = []
    for pilot in PILOTS:
        coll = None
        api_files = sorted((EXP / "predictions" / "api" / pilot).glob("*__k0.jsonl"))  # api_predict.py
        for arm in arms(pilot) + [f"api:{f.stem.split('__')[0]}" for f in api_files]:
            api = arm.startswith("api:")
            f = (EXP / "predictions" / "api" / pilot / f"{arm[4:]}__k0.jsonl") if api else pred_path(pilot, arm)
            if not f.exists() or not (api or f.with_suffix(".summary.json").exists()):
                continue
            recs = _records(f)
            if api:  # score like the local runs: plain text, NFC; skip failed calls
                from churro import to_text
                from predict import cer

                recs = [r | {"prediction": to_text(r["prediction"] or ""),
                             "cer": cer(to_text(r["prediction"] or ""), r["reference"], "NFC")}
                        for r in recs if not r.get("error")]  # fmt: skip
            if pilot.startswith("news_"):
                recs = _repair(recs)
            if not recs:
                continue
            coll = coll if coll is not None else _collections(pilot)
            ref = sum(max(len(r["reference"]), 1) for r in recs)
            cers = sorted(r["cer"] for r in recs)
            # order-free character error: works for scripts written without spaces between words
            from churro import to_text  # CHURRO-3B answers in XML; the CER is computed on its text

            def bag_errors(pred: str, ref: str) -> int:
                p, q = Counter(to_text(pred)), Counter(ref)
                return sum(((q - p) + (p - q)).values())

            bag = sum(bag_errors(r["prediction"], r["reference"]) for r in recs)
            row = {"pilot": pilot, "use_case": PILOTS[pilot]["use_case"], "arm": arm, "examples": len(recs),
                   "cer": sum(r["cer"] * max(len(r["reference"]), 1) for r in recs) / ref,
                   "median_cer": cers[len(cers) // 2], "over_0.5": sum(c > 0.5 for c in cers),
                   "bag_of_chars_error": bag / ref, "loops": sum(bool(r.get("loop")) for r in recs),
                   "retried": sum(bool(r.get("retried")) for r in recs)}  # fmt: skip
            by = {}
            for r in recs:
                by.setdefault(coll[r["index"]], []).append(r)
            for c, rs in sorted(by.items()):
                if c:
                    row[f"cer_{c}"] = sum(r["cer"] * max(len(r["reference"]), 1) for r in rs) / sum(
                        max(len(r["reference"]), 1) for r in rs)
            rows.append(row | char_class_report(recs))
            if PILOTS[pilot].get("join_pages") and not api:  # region answers joined per page, scored as a page
                rows.append(_joined(pilot, arm, recs))
    out = EXP / "pilots_results.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")
    for r in rows:
        per = "  ".join(f"{k[4:]} {v:.3f}" for k, v in r.items() if k.startswith("cer_"))
        print(f"  {r['pilot']:16} {r['arm']:9} n={r['examples']:3}  CER {r['cer']:.3f}  median {r['median_cer']:.3f}  "
              f">0.5: {r['over_0.5']:2}  bag-of-chars {r.get('bag_of_chars_error', float('nan')):.3f}  loops {r.get('loops', '-')}  | {per}")


if __name__ == "__main__":
    app()
