"""Case C: is an unfamiliar script a vision problem or a language problem?

Four cells, each about 2,500 training lines, fine-tuning Qwen3-VL-8B with LoRA on different parts:

    cell       script        language      data
    control    familiar      familiar      CREMMA Medieval (Old French lines, HTR-United)
    oldnorse   familiar*     unfamiliar    Bifrost 423 lines + OICEN-HTR AM 519 a 4to (2,363)
    kurrent    unfamiliar    familiar      Tübingen Senatsprotokolle 1799-1847 (ubtue/Ground-Truth, CC0)
    syriac     unfamiliar    unfamiliar    MS Jerusalem SMM 36 (Zenodo 18157525, CC BY 4.0);
                                           extra test: ÖNB Cod. Syr. 1 (Zenodo 14714089), another scribe, Serto

    * Latin script, but with MUFI letters and abbreviation marks.

Arms: n0 (untrained), V (vision tower), L (language model), VL (both), VLM (both + projector),
D (the repo's default: language + the vision tower's MLP layers).

Experiment V (is D or VL the better default?) repeats D and VL with seeds 2 and 3
(--seed 2 --seed 3): a different 2,500-line subset and training seed. Names get _s2 / _s3.

    python experiments/case_c.py split        # train/test folders for kurrent and syriac (symlinks)
    python experiments/case_c.py configs
    python experiments/case_c.py submit [--cell kurrent] [--dry-run]
    python experiments/case_c.py collect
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

app = typer.Typer(add_completion=False)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # analysis.py, churro.py
ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
NAME = "case_c"
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
TRAIN_LINES = 2500

ARMS = {
    "n0": None,
    "V": "preset:vision",
    "L": "preset:language",
    "VL": "preset:language+vision",
    "VLM": "preset:language+vision+merger",
    "D": "preset:language+vision_mlp",
}
EXCLUDE = ["GraphicZone", "SealZone", "DigitizationArtefactZone", "StampZone", "MusicZone", "DamageZone"]
KURRENT = "data/kurrent_tuebingen/Senatsprotokolle"
KURRENT_TEST_VOLUME = "UAT_047_25"
SYRIAC = "data/syriac_smm36"
SYRIAC_TEST_FROM = 257  # scans 0257-0269 (the end of the manuscript): about 1,000 lines

CELLS = {
    "control": {"source": "xml", "path": "data/cremma-medieval/data", "unit": "line",
                "xml_exclude": ["*.chocomufin.xml"], "exclude_types": EXCLUDE,
                "min_chars": 2, "eval_fraction": 0.0, "test_fraction": 0.05, "seed": 42, "max_test_samples": 1000},
    "oldnorse": {"sources": [
        {"source": "xml", "path": "data/bifrost/bifrost_01/bifrost_01_data", "unit": "line", "min_chars": 2},
        {"source": "xml", "path": "data/oicen/gt/AlexS", "unit": "line", "min_chars": 2,
         "xml_exclude": ["AlexS-013.xml", "AlexS-014.xml"],  # Bifrost test pages
         "char_map": {"ı": "i", "ꞇ": "t", "ſ": "s", "ꝩ": "v", "ꝺ": "d"},
         "eval_fraction": 0.0, "test_fraction": 0.0, "seed": 42}]},
    "kurrent": {"source": "xml", "path": "data/kurrent_tuebingen/split", "unit": "line", "min_chars": 2, "exclude_types": EXCLUDE},
    "syriac": {"source": "xml", "path": f"{SYRIAC}/split", "unit": "line", "min_chars": 2, "exclude_types": EXCLUDE},
}  # fmt: skip
EXTRA_TESTS = {  # cell: {test name: data section}
    "syriac": {"onb": {"source": "xml", "path": "data/syriac_onb1", "unit": "line", "min_chars": 2,
                       "exclude_types": EXCLUDE, "eval_fraction": 0.0, "test_fraction": 1.0}},
}  # fmt: skip
SECONDS_PER_LINE = {"control": 0.4, "oldnorse": 0.6, "kurrent": 1.0, "syriac": 0.4}  # per epoch, 8B


def _image_for(xml: Path) -> Path:
    text = xml.read_text(errors="ignore")
    name = (re.search(r'imageFilename="([^"]+)"', text) or re.search(r"<fileName>([^<]+)</fileName>", text)).group(1)
    for d in (xml.parent, xml.parent.parent, xml.parent / "images", xml.parent.parent / "images"):
        for cand in (d / Path(name).name, *d.glob(Path(name).stem + ".*")):
            if cand.exists() and cand.suffix.lower() != ".xml":
                return cand
    raise FileNotFoundError(f"no image for {xml} ({name})")


def _header_fix(xml: Path, image: Path) -> str | None:
    """PAGE text with imageWidth/imageHeight corrected, if the header is wrong; else None.

    Three Tübingen volumes (UAT_047_22, _24, _25) declare twice the real image size while
    their coordinates are in the real image's pixels, so the loader would halve every
    coordinate and crop blank paper. Fix the header only when every x coordinate fits the
    real image (a genuinely downscaled image would have coordinates beyond it).
    """
    from PIL import Image

    text = xml.read_text()
    m = re.search(r'imageWidth="(\d+)"\s+imageHeight="(\d+)"', text)
    if not m:
        return None
    w, h = Image.open(image).size
    if (int(m.group(1)), int(m.group(2))) == (w, h):
        return None
    xs = [float(v) for pts in re.findall(r'points="([^"]+)"', text) for v in pts.replace(" ", ",").split(",")[0::2]]
    if xs and max(xs) <= w * 1.02:
        return text[: m.start()] + f'imageWidth="{w}" imageHeight="{h}"' + text[m.end():]
    return None


def _link(xmls: list[Path], dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    fixed = 0
    for x in xmls:
        img = _image_for(x)
        for f in (x, img):
            link = dest / f.name
            if link.is_symlink() or link.exists():
                link.unlink()
            corrected = _header_fix(x, img) if f == x else None
            if corrected:
                link.write_text(corrected)
                fixed += 1
            else:
                link.symlink_to(f.resolve())
    return fixed


@app.command()
def split():
    """Kurrent: one volume held out. Syriac: a block of scans at the end held out (two pages per scan)."""
    vols = sorted((ROOT / KURRENT).glob("UAT_*/page/*.xml"))
    test = [x for x in vols if x.parts[-3] == KURRENT_TEST_VOLUME]
    fixed = _link([x for x in vols if x not in test], ROOT / "data/kurrent_tuebingen/split/train")
    fixed += _link(test, ROOT / "data/kurrent_tuebingen/split/test")
    print(f"Kurrent: {len(vols) - len(test)} train pages, {len(test)} test pages ({KURRENT_TEST_VOLUME}); "
          f"{fixed} XML headers corrected to the real image size")
    scans = sorted(p for p in (ROOT / SYRIAC).glob("*.xml") if re.match(r"\d{4}_", p.name))
    test = [x for x in scans if int(x.name[:4]) >= SYRIAC_TEST_FROM]
    _link([x for x in scans if x not in test], ROOT / SYRIAC / "split/train")
    _link(test, ROOT / SYRIAC / "split/test")
    print(f"Syriac: {len(scans) - len(test)} train scans, {len(test)} test scans (from {SYRIAC_TEST_FROM:04d})")


def run_name(cell: str, arm: str, seed: int = 1) -> str:
    return f"{cell}_{arm}" + (f"_s{seed}" if seed > 1 else "")


def make(cell: str, arm: str, test: str | None = None, seed: int = 1) -> dict:
    data = json.loads(json.dumps(CELLS[cell]))
    if test:
        data = json.loads(json.dumps(EXTRA_TESTS[cell][test]))
    elif ARMS[arm] and cell != "oldnorse":  # oldnorse already has ~2,800 lines in all
        data |= {"max_train_samples": TRAIN_LINES, "subset_seed": seed}
    cfg = {
        "model": {"name": MODEL, "quantization": "none", "chat_template_kwargs": {"enable_thinking": False}},
        "data": data,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": ARMS[arm] or "preset:language+vision_mlp"},
        "training": {"output_dir": f"experiments/runs/{NAME}/{run_name(cell, arm, seed)}", "num_train_epochs": 3,
                     "learning_rate": 1.0e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0.05,
                     "logging_steps": 5, "save_strategy": "no", "dataloader_num_workers": 4,
                     "per_device_train_batch_size": 8, "gradient_accumulation_steps": 2},
        "predict": {"max_new_tokens": 128},
    }  # fmt: skip
    if seed > 1:
        cfg["training"]["seed"] = seed
    return cfg


SEEDED = ["D", "VL"]  # arms repeated with seeds 2 and 3 (Experiment V)


def cfg_path(cell: str, arm: str, test: str | None = None, seed: int = 1) -> Path:
    return EXP / "configs" / NAME / f"{run_name(cell, arm, seed)}{'__' + test if test else ''}.yaml"


@app.command()
def configs():
    n = 0
    for cell in CELLS:
        for arm in ARMS:
            for seed in [1, 2, 3] if arm in SEEDED else [1]:
                for test in [None, *EXTRA_TESTS.get(cell, {})]:
                    p = cfg_path(cell, arm, test, seed)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(yaml.safe_dump(make(cell, arm, test, seed), sort_keys=False, allow_unicode=True))
                    n += 1
    print(f"Wrote {n} configs under {cfg_path('x', 'y').parent}")


def _sbatch(args: list[str], dry_run: bool) -> str | None:
    if dry_run:
        print("  sbatch " + " ".join(args))
        return "DRY"
    out = subprocess.run(["sbatch", "--parsable", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.strip().split(";")[0]


def _time(minutes: float) -> list[str]:
    if minutes <= 45:
        return ["--qos=gpu-test", "--time=01:00:00"]
    m = int(minutes * 1.5) + 10
    return [f"--time={m // 60:02d}:{m % 60:02d}:00"]


@app.command()
def submit(cell: list[str] = typer.Option(None), arm: list[str] = typer.Option(None),
           seed: list[int] = typer.Option([1]), dry_run: bool = typer.Option(False)):
    """Train (if needed) and predict. Runs with seed > 1 train and predict in one job
    (experiments/train_predict.slurm), which keeps them out of the gpu-test queue limit."""
    queued = set(subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True).stdout.split())
    for c in cell or CELLS:
        lines = 2786 if c == "oldnorse" else TRAIN_LINES
        for a in arm or ARMS:
            for sd in seed:
                if sd > 1 and a not in SEEDED:
                    continue
                run = run_name(c, a, sd)
                adapter = f"experiments/runs/{NAME}/{run}/final"
                tests = []
                for test in [None, *EXTRA_TESTS.get(c, {})]:
                    out = EXP / "predictions" / NAME / f"{run}{'__' + test if test else ''}.jsonl"
                    job = f"cc-{run}-{test or 'test'}"
                    if not (out.with_suffix(".summary.json").exists() or job in queued):
                        out.parent.mkdir(parents=True, exist_ok=True)
                        tests.append((test, job, out))
                trained = (ROOT / adapter).exists() or not ARMS[a]
                if a in SEEDED and not trained:  # one job: train, then every test
                    if f"cc-{run}" in queued or not tests:
                        continue
                    minutes = lines * 3 * SECONDS_PER_LINE[c] / 60 + 10 * len(tests) + 5
                    m = int(minutes * 1.4) + 10
                    _sbatch(["--constraint=gpu80", f"--job-name=cc-{run}", "--gres=gpu:1", f"--time={m // 60:02d}:{m % 60:02d}:00",
                             "experiments/train_predict.slurm", str(cfg_path(c, a, None, sd).relative_to(ROOT)), adapter, "32",
                             *[x for t, _, o in tests for x in (str(cfg_path(c, a, t, sd).relative_to(ROOT)), str(o.relative_to(ROOT)))]],
                            dry_run)  # fmt: skip
                    continue
                tid = None
                if not trained and f"cc-{run}" not in queued:
                    tid = _sbatch(["--constraint=gpu80", f"--job-name=cc-{run}", "--gres=gpu:1",
                                   *_time(lines * 3 * SECONDS_PER_LINE[c] / 60 + 10),
                                   "train.slurm", str(cfg_path(c, a, None, sd).relative_to(ROOT))], dry_run)  # fmt: skip
                for test, job, out in tests:
                    dep = [f"--dependency=afterok:{tid}"] if tid else []
                    _sbatch(["--constraint=gpu80", f"--job-name={job}", "--gres=gpu:1", "--qos=gpu-test", "--time=01:00:00", *dep,
                             "predict.slurm", str(cfg_path(c, a, test, sd).relative_to(ROOT)),
                             *(["--adapter", adapter] if ARMS[a] else ["--no-adapter"]),
                             "--batch-size", "32", "--out", str(out.relative_to(ROOT))], dry_run)  # fmt: skip


@app.command()
def collect():
    from analysis import char_class_report

    rows = []
    for f in sorted((EXP / "predictions" / NAME).glob("*.jsonl")):
        recs = {}
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["index"]] = r
        recs = list(recs.values())
        run, _, test = f.stem.partition("__")
        m = re.match(r"([^_]+)_([A-Za-z0-9]+?)(?:_s(\d+))?$", run)
        cell, arm, seed = m.group(1), m.group(2), int(m.group(3) or 1)
        ref = sum(max(len(r["reference"]), 1) for r in recs)
        cers = sorted(r["cer"] for r in recs)
        rows.append({"cell": cell, "arm": arm, "seed": seed, "test": test or "test", "lines": len(recs),
                     "cer": sum(r["cer"] * max(len(r["reference"]), 1) for r in recs) / ref,
                     "median_cer": cers[len(cers) // 2]} | char_class_report(recs))  # fmt: skip
    out = EXP / "case_c_results.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")
    for r in rows:
        print(f"  {r['cell']:9} {r['arm']:4} s{r['seed']} {r['test']:5} lines {r['lines']:4}  CER {r['cer']:.3f}  median {r['median_cer']:.3f}")


if __name__ == "__main__":
    app()
