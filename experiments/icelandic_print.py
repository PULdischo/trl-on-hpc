"""Icelandic print (Case A, typed track): page images + transcriptions from Lækningabók (1834).

Source: github.com/thorkellmani/Laekningasafn (formerly transcription-depot). Its transcriptions
are CC0 and mark each printed page ("## Printed page 194 — PDF 207"); the scans come from
Bækur.is, whose reuse terms are unverified: keep the images local, do not publish them, and
do not send them to API models.

    # login/vis node, once: PDFs and transcriptions are in data/is-print/raw (see build --help)
    uv run --with pypdfium2 python experiments/icelandic_print.py build
    python experiments/icelandic_print.py configs
    python experiments/icelandic_print.py submit [--dry-run]
    python experiments/icelandic_print.py collect

Only pages that start and end inside one transcription file are kept (a page that runs
across two files can't be cut reliably), and the register/index pages are left out.
Test pages: chapter 4, a contiguous block, so test pages never neighbour training pages.
"""

from __future__ import annotations

import json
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
RAW = ROOT / "data/is-print/raw"
OUT = ROOT / "data/is-print/laekningabok"
NAME = "icelandic_print"
FILES = ["front-matter", *[f"chapters_{i:02d}" for i in range(1, 11)], "back-matter_recipes",
         "back-matter_errata", "back-matter_closing-pages"]  # fmt: skip
TEST_FILES = {"chapters_04"}
MARK = re.compile(r"^## Printed page (.+?) — PDF (\d+)\s*$", re.M)
PROMPT = "Transcribe all the text on this page, line by line. Keep the original spelling and letter forms."

QWEN8B = "Qwen/Qwen3-VL-8B-Instruct"
CHURRO3B = "stanford-oval/churro-3B"
CHURRO_SYSTEM = "Transcribe the entirety of this historical document to XML format."
RUNS = {  # name: (model, training pages, epochs)
    "qwen3vl8b_n0": (QWEN8B, 0, 3),
    "churro3b_n0": (CHURRO3B, 0, 3),
    "qwen3vl8b_n50": (QWEN8B, 50, 3),
    "qwen3vl8b_all": (QWEN8B, None, 3),
    "churro3b_all": (CHURRO3B, None, 3),
}


def clean(md: str) -> str:
    """Markdown transcription of one printed page -> plain text as printed."""
    out = []
    for line in md.splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"Running head: `([^`]*)`", s)
        if m:
            out.append(m.group(1))
            continue
        s = re.sub(r"^#+\s*", "", s)          # headings are printed text
        s = re.sub(r"^>\s?", "", s)           # footnotes are block quotes
        s = re.sub(r"^- (?=\S)", "", s)       # list bullets
        s = s.replace("**", "").replace("\\*", "\x00").replace("*", "").replace("\x00", "*")
        s = re.sub(r"\\(.)", r"\1", s)        # other markdown escapes
        out.append(s)
    return "\n".join(out)


def pages() -> list[dict]:
    rows = []
    for name in FILES:
        text = (RAW / "md/laekningabok" / f"{name}.md").read_text()
        marks = list(MARK.finditer(text))
        for a, b in zip(marks, marks[1:]):  # the last page of a file runs into the next file: skip it
            body = clean(text[a.end():b.start()])
            if len(body) >= 50:
                rows.append({"pdf_page": int(a.group(2)), "printed": a.group(1), "file": name,
                             "split": "test" if name in TEST_FILES else "train", "response": body})  # fmt: skip
    return rows


@app.command()
def build(dpi: int = 300):
    """Render the kept pages from the PDF and write metadata.jsonl (needs pypdfium2: run with uv --with)."""
    import pypdfium2 as pdfium

    OUT.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(str(RAW / "Laekningabok_fyrir.pdf"))
    rows = pages()
    with (OUT / "metadata.jsonl").open("w") as f:
        for r in rows:
            name = f"pdf{r['pdf_page']:03d}.jpg"
            if not (OUT / name).exists():
                pdf[r["pdf_page"] - 1].render(scale=dpi / 72).to_pil().convert("RGB").save(OUT / name, quality=90)
            f.write(json.dumps({"file_name": name, **r}, ensure_ascii=False) + "\n")
    n = {s: sum(r["split"] == s for r in rows) for s in ("train", "test")}
    print(f"Wrote {len(rows)} pages to {OUT}: {n}; source commit {(RAW / 'COMMIT').read_text().strip()[:10]}")


def make(run: str) -> dict:
    model, n, epochs = RUNS[run]
    data = {"source": "folder", "path": str(OUT.relative_to(ROOT)), "max_image_size": 1536}
    if n:
        data |= {"max_train_samples": n, "subset_seed": 1}
    if model == CHURRO3B:
        data |= {"system_prompt": CHURRO_SYSTEM, "prompt": ""}
    else:
        data |= {"prompt": PROMPT}
    is_8b = model == QWEN8B
    return {
        "model": {"name": model, "quantization": "none"} | ({"chat_template_kwargs": {"enable_thinking": False}} if is_8b else {}),
        "data": data,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05,
                 "target_modules": "preset:language+vision_mlp" if is_8b else
                 ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        "training": {"output_dir": f"experiments/runs/{NAME}/{run}", "num_train_epochs": epochs,
                     "learning_rate": 1.0e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0.05,
                     "logging_steps": 5, "save_strategy": "no", "dataloader_num_workers": 4,
                     "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8},
        "predict": {"max_new_tokens": 4096, "batch_size": 4, "retry_loops": {"no_repeat_ngram_size": 12}},
    }  # fmt: skip


def cfg_path(run: str) -> Path:
    return EXP / "configs" / NAME / f"{run}.yaml"


@app.command()
def configs():
    for run in RUNS:
        p = cfg_path(run)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(make(run), sort_keys=False, allow_unicode=True))
    print(f"Wrote {len(RUNS)} configs under {cfg_path('x').parent}")


def _sbatch(args: list[str], dry_run: bool) -> str | None:
    if dry_run:
        print("  sbatch " + " ".join(args))
        return "DRY"
    out = subprocess.run(["sbatch", "--parsable", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.strip().split(";")[0]


@app.command()
def submit(dry_run: bool = typer.Option(False)):
    """Train (normal queue) and score each run; about 180 training pages, 40 test pages."""
    for run, (model, n, _) in RUNS.items():
        adapter = f"experiments/runs/{NAME}/{run}/final"
        tid = None
        if n != 0 and not (ROOT / adapter).exists():
            pages_ = n or 200
            minutes = pages_ * 3 * (2.8 if model == CHURRO3B else 1.5) / 60 + 10
            t = max(int(minutes * 1.5) + 10, 60)
            tid = _sbatch(["--constraint=gpu80", f"--job-name=isp-{run}", "--gres=gpu:1", f"--time={t // 60:02d}:{t % 60:02d}:00",
                           "train.slurm", str(cfg_path(run).relative_to(ROOT))], dry_run)  # fmt: skip
        out = EXP / "predictions" / NAME / f"{run}.jsonl"
        if out.with_suffix(".summary.json").exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        dep = [f"--dependency=afterok:{tid}"] if tid else []
        _sbatch(["--constraint=gpu80", f"--job-name=isp-{run}-test", "--gres=gpu:1", "--time=01:30:00", *dep,
                 "predict.slurm", str(cfg_path(run).relative_to(ROOT)), *(["--adapter", adapter] if n != 0 else ["--no-adapter"]),
                 "--batch-size", "4", "--out", str(out.relative_to(ROOT))], dry_run)  # fmt: skip


@app.command()
def collect():
    from analysis import char_class_report

    for f in sorted((EXP / "predictions" / NAME).glob("*.jsonl")):
        recs = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        ref = sum(max(len(r["reference"]), 1) for r in recs)
        cer = sum(r["cer"] * max(len(r["reference"]), 1) for r in recs) / ref
        cers = sorted(r["cer"] for r in recs)
        rep = char_class_report(recs)
        print(f"  {f.stem:16} pages {len(recs):3}  CER {cer:.3f}  median {cers[len(cers) // 2]:.3f}  "
              f"capped {sum(bool(r.get('hit_max_new_tokens')) for r in recs)}  "
              + "  ".join(f"{k} {v:.2f}" for k, v in rep.items() if k.startswith("err_") and v == v))  # fmt: skip


if __name__ == "__main__":
    app()
