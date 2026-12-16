"""Experiment 2: transcription with conventions on GAM pages (see experiments/BEYOND_TEXT_PLAN.md).

The GAM records hold personal information. Everything that contains page text or images (the training
set, predictions, adapters, Slurm logs) is written under GAM_RUNS, a group-only folder outside this
repository. This script prints and writes only aggregate numbers here.

    python experiments/gam_transcription.py build      # CPU Slurm job: images + metadata.jsonl in GAM_RUNS
    python experiments/gam_transcription.py configs    # write the training configs (paths only)
    python experiments/gam_transcription.py submit     # train + predict jobs on GPU
    python experiments/gam_transcription.py score      # aggregates -> experiments/gam_transcription.csv

Data: Haverford volunteer transcriptions that gam_db marks as usable (best_text_version =
haverford_volunteer), split by folder. The 8 public cases (archivogam.haverford.edu/en/acceso) are always
in the test set. Pages the volunteers did not finish (sin_correcciones, en_progreso) are kept out of the
test and eval sets.
"""

from __future__ import annotations

import collections
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GAM_DB = Path("/scratch/gpfs/MM4/apjanco/gam_db/build/gam.sqlite")
GAM_SHARDS = Path("/scratch/gpfs/MM4/apjanco/gam_db/build/image_shards.json")
GAM_IMAGES = Path("/scratch/gpfs/MM4/apjanco/gam_cases/data/release/gam_adroit/data")
GAM_RUNS = Path("/scratch/gpfs/MM4/apjanco/gam_db/runs/trl/exp2")
DATA = GAM_RUNS / "data"
CONFIGS = ROOT / "experiments/configs/gam_transcription"
CSV = ROOT / "experiments/gam_transcription.csv"

PUBLIC = ["des_001_003_016", "des_001_005_012", "des_002_001_006", "des_002_002_006",
          "des_002_003_010", "des_002_004_011", "des_004_003_024", "des_028_001_039"]
UNFINISHED = {"sin_correcciones", "en_progreso"}
N_TEST_OTHER, N_EVAL, SEED = 100, 40, 0
STORE_SIDE = 2048  # images are stored at this size; configs shrink them further

PROMPT = """Transcribe todo el texto de esta página de un documento de archivo (Guatemala, 1960–2010).

Reglas:
- Transcribe exactamente lo que está escrito, con la ortografía, abreviaturas y errores originales.
- Conserva los saltos de línea del original.
- Texto plano: sin Markdown, sin asteriscos, sin tablas.
- En formularios, escribe la etiqueta impresa seguida de lo escrito a mano.
- Casillas: [_] para una casilla u opción sin marcar, [x] para una marcada.
- Línea en blanco para rellenar, sin nada escrito: [___].
- No describas firmas, sellos ni fotografías; transcribe solo su texto legible.
- Ignora el texto que se transparenta desde el reverso de la hoja.
- No repitas líneas. No añadas comentarios ni traducciones.

Responde solo con la transcripción."""

app = typer.Typer(add_completion=False)


# --------------------------------------------------------------------------- #
# Text normalisation and scoring
# --------------------------------------------------------------------------- #
def normalize_conventions(t: str) -> str:
    """One marker vocabulary: any run of blank underscores (bracketed or not) -> [___]. Non-breaking
    spaces (volunteer texts carry long runs of them from page layout) become plain spaces, and runs of
    blank lines collapse to one."""
    t = t.replace("\xa0", " ").replace("\u200b", "")
    t = re.sub(r"\[\s*_{2,}\s*\]", "[___]", t)
    t = re.sub(r"(?<![\[_])_{3,}(?![\]_])", "[___]", t)
    t = re.sub(r"\[\s*[xX]\s*\]", "[x]", t)
    t = re.sub(r"\[\s*_\s*\]", "[_]", t)
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in t.strip().splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


MARKER = re.compile(r"\[(?:_+|x|X|firma|ilegible|fotograf[ií]a|en blanco|sello|tachado)(?::\s*([^\]]*))?\]")


def text_only(t: str) -> str:
    """Drop every marker (keeping the text inside [sello: ...] / [tachado: ...]), underscores and empty
    lines, so that models with different marker conventions can be compared on the words alone."""
    t = MARKER.sub(lambda m: m.group(1) or " ", t)
    t = re.sub(r"_+", " ", t)
    lines = [re.sub(r"\s+", " ", l).strip() for l in t.splitlines()]
    return "\n".join(l for l in lines if l)


MARKDOWN = r"^\s*#{1,6} |\*\*|^\s*\|.*\|\s*$"  # headings, bold, table rows (not form dashes)


def convention_flags(pred: str) -> dict:
    return {
        "markdown": bool(re.search(MARKDOWN, pred, re.M)),
        "english_marker": bool(re.search(r"\[(illegible|signature|stamp|blank|photo|crossed)", pred, re.I)),
        "reasoning": bool(re.search(r"<think>|</think>|^(Here is|Aquí está|The (page|image))", pred, re.M | re.I)),
        "other_marker": bool(re.search(r"\[(firma|sello|ilegible|fotograf|tachado|en blanco)", pred, re.I)),
    }


def unmatched_lines(pred: str, ref: str, thr: int = 70) -> tuple[int, int]:
    """Predicted lines (4+ characters) that do not appear, even approximately, anywhere in the reference:
    a proxy for invented text such as form labels read from bleed-through. Line breaks are ignored,
    because volunteers often joined the page's lines. Returns (unmatched, total)."""
    from rapidfuzz import fuzz

    ref_flat = text_only(ref).replace("\n", " ")
    pl = [l for l in text_only(pred).splitlines() if len(l) >= 4]
    return sum(fuzz.partial_ratio(l, ref_flat) < thr for l in pl), len(pl)


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def _pages():
    db = sqlite3.connect(f"file:{GAM_DB}?mode=ro", uri=True)
    q = """SELECT p.page_uuid, p.folder_id, coalesce(p.haverford_status, ''), t.text,
                  p.v3_text_version, (SELECT text FROM page_text v WHERE v.page_uuid = p.page_uuid
                                      AND v.version = p.v3_text_version)
           FROM page_text t JOIN page p USING (page_uuid)
           WHERE t.version = 'haverford_volunteer' AND p.best_text_version = 'haverford_volunteer'
             AND p.duplicate_of IS NULL"""
    return [dict(zip(["uuid", "folder", "status", "text", "v3_version", "v3_text"], r)) for r in db.execute(q)]


def _split(pages):
    pages = [p for p in pages if len(normalize_conventions(p["text"])) >= 50]
    by_folder = collections.defaultdict(list)
    for p in pages:
        by_folder[p["folder"]].append(p)
    others = sorted(f for f in by_folder if f not in PUBLIC)
    random.Random(SEED).shuffle(others)
    split_of = {f: "test" for f in PUBLIC}
    n_test = n_eval = 0
    for f in others:  # folders whose pages are mostly finished go to test/eval first
        finished = [p for p in by_folder[f] if p["status"] not in UNFINISHED]
        if n_test < N_TEST_OTHER and finished:
            split_of[f], n_test = "test", n_test + len(finished)
        elif n_eval < N_EVAL and finished:
            split_of[f], n_eval = "eval", n_eval + len(finished)
        else:
            split_of[f] = "train"
    out = []
    for p in pages:
        s = split_of.get(p["folder"], "train")
        if s != "train" and p["status"] in UNFINISHED:
            continue
        out.append({**p, "split": s, "public": p["folder"] in PUBLIC})
    return out


@app.command()
def build(local: bool = typer.Option(False, help="Run here instead of submitting a CPU job")):
    """Extract the page images and write metadata.jsonl (group-only folder)."""
    if not local:
        GAM_RUNS.joinpath("logs").mkdir(parents=True, exist_ok=True)
        _sbatch(["--job-name=gam2-build", "--cpus-per-task=4", "--mem=32G", "--time=01:00:00",
                 f"--output={GAM_RUNS}/logs/%x-%j.out"],
                f"python experiments/gam_transcription.py build --local", gpu=False)
        return
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    os.umask(0o007)
    rows = _split(_pages())
    shards = json.loads(GAM_SHARDS.read_text())
    want = collections.defaultdict(set)
    for r in rows:
        want[shards[r["uuid"]]].add(r["uuid"])
    img_dir = DATA / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i, (shard, uuids) in enumerate(sorted(want.items())):
        todo = {u for u in uuids if not (img_dir / f"{u}.jpg").exists()}
        if not todo:
            continue
        t = pq.read_table(GAM_IMAGES / shard, columns=["uuid", "image"])
        for u, im in zip(t.column("uuid").to_pylist(), t.column("image").to_pylist()):
            if u in todo:
                img = Image.open(io.BytesIO(im["bytes"])).convert("RGB")
                img.thumbnail((STORE_SIDE, STORE_SIDE), Image.LANCZOS)
                img.save(img_dir / f"{u}.jpg", quality=92)
        print(f"shard {i + 1}/{len(want)}", flush=True)
    with (DATA / "metadata.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({"file_name": f"images/{r['uuid']}.jpg", "example_id": r["uuid"],
                                "split": r["split"], "response": normalize_conventions(r["text"]),
                                "prompt": PROMPT}, ensure_ascii=False) + "\n")
    with (DATA / "pages.jsonl").open("w") as f:  # side table for scoring; not read by training
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("uuid", "folder", "status", "split", "public",
                                                  "v3_version", "v3_text")}, ensure_ascii=False) + "\n")
    c = collections.Counter((r["split"], r["public"]) for r in rows)
    folders = collections.Counter(r["split"] for r in {(r["folder"], r["split"]): r for r in rows}.values())
    print("pages by (split, public):", dict(c), "| folders by split:", dict(folders))


# --------------------------------------------------------------------------- #
# configs and submit
# --------------------------------------------------------------------------- #
# name -> (training pages or 0 for none, image size)
CONDITIONS = {
    "qwen3vl8b_n0": (0, 1536),
    "qwen3vl8b_n0_2048": (0, 2048),
    "qwen3vl8b_n100": (100, 1536),
    "qwen3vl8b_n250": (250, 1536),
    "qwen3vl8b_nall": (None, 1536),
    "qwen3vl8b_nall_2048": (None, 2048),
}


@app.command()
def configs():
    import yaml

    CONFIGS.mkdir(parents=True, exist_ok=True)
    for name, (n, side) in CONDITIONS.items():
        data = {"source": "folder", "path": str(DATA), "max_image_size": side, "subset_seed": 1}
        if n:
            data["max_train_samples"] = n
        cfg = {
            "model": {"name": "Qwen/Qwen3-VL-8B-Instruct", "quantization": "none",
                      "chat_template_kwargs": {"enable_thinking": False}},
            "data": data,
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "preset:language+vision_mlp"},
            "training": {"output_dir": str(GAM_RUNS / "runs" / name), "num_train_epochs": 3,
                         "learning_rate": 1e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0.05,
                         "logging_steps": 5, "save_strategy": "no", "dataloader_num_workers": 4,
                         "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8},
            "predict": {"max_new_tokens": 4096, "retry_loops": {"no_repeat_ngram_size": 12}},
        }
        (CONFIGS / f"{name}.yaml").write_text(
            "# Experiment 2 (GAM). Data and outputs live in the group-only gam_db folder, never in this repo.\n"
            + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        print("wrote", CONFIGS / f"{name}.yaml")


def _sbatch(opts: list[str], cmd: str, gpu: bool = True) -> str:
    args = ["sbatch", "--parsable", f"--chdir={ROOT}", *opts,
            "--wrap", f"umask 007 && source ./job_env.sh && {cmd}" if gpu else
            f"umask 007 && source .venv/bin/activate && {cmd}"]
    jid = subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()
    print(f"submitted {jid}: {opts[0] if opts else ''}")
    return jid


def _pred_path(name: str) -> Path:
    return GAM_RUNS / "predictions" / f"{name}.jsonl"


@app.command()
def submit(only: list[str] = typer.Option(None), predict_only: bool = False):
    (GAM_RUNS / "logs").mkdir(parents=True, exist_ok=True)
    (GAM_RUNS / "predictions").mkdir(parents=True, exist_ok=True)
    for name, (n, side) in CONDITIONS.items():
        if only and name not in only:
            continue
        cfg = CONFIGS / f"{name}.yaml"
        common = ["--gres=gpu:1", "--constraint=gpu80", "--mem=64G", f"--output={GAM_RUNS}/logs/%x-%j.out"]
        dep = []
        adapter = GAM_RUNS / "runs" / name / "final"
        if n != 0 and not predict_only:
            hours = 3 if (n is None and side == 2048) else 2
            jid = _sbatch([f"--job-name=gam2-train-{name}", *common, f"--time={hours}:00:00"],
                          f"python train.py {cfg}")
            dep = [f"--dependency=afterok:{jid}"]
        how = "--no-adapter" if n == 0 else f"--adapter {adapter}"
        _sbatch([f"--job-name=gam2-pred-{name}", *common, "--time=2:00:00", *dep],
                f"python predict.py {cfg} {how} --split test --batch-size 4 --out {_pred_path(name)}")


# --------------------------------------------------------------------------- #
# score
# --------------------------------------------------------------------------- #
@app.command()
def score():
    import csv

    from predict import cer, looks_like_loop

    pages = [json.loads(l) for l in (DATA / "pages.jsonl").open()]
    test = [p for p in pages if p["split"] == "test"]
    meta = [json.loads(l) for l in (DATA / "metadata.jsonl").open()]
    refs = {m["example_id"]: m["response"] for m in meta if m["split"] == "test"}
    order = [m["example_id"] for m in meta if m["split"] == "test"]  # predict.py keeps this order
    public = {p["uuid"]: p["public"] for p in test}

    systems = {"qwen36_27b_zeroshot (htr_v2/v21)": {p["uuid"]: normalize_conventions(p["v3_text"] or "")
                                                     for p in test}}
    capped, looped = {}, {}
    for name in CONDITIONS:
        f = _pred_path(name)
        if not f.exists():
            continue
        recs = [json.loads(l) for l in f.open()]
        systems[name] = {order[r["index"]]: normalize_conventions(r["prediction"]) for r in recs}
        capped[name] = {order[r["index"]]: r["hit_max_new_tokens"] for r in recs}
        looped[name] = {order[r["index"]]: r["hit_max_new_tokens"] and looks_like_loop(r["prediction"], n_tokens=r["tokens"])
                        for r in recs}

    out = []
    for name, preds in systems.items():
        for subset in ("all", "public", "other"):
            ids = [u for u in order if u in preds and (subset == "all" or public[u] == (subset == "public"))]
            if not ids:
                continue
            n = len(ids)
            c_conv = sorted(cer(preds[u], refs[u]) for u in ids)
            c_text = sorted(cer(text_only(preds[u]), text_only(refs[u])) for u in ids)
            flags = [convention_flags(preds[u]) for u in ids]
            for u, fl in zip(ids, flags):  # volunteers use ** on a few pages: only count Markdown they didn't
                fl["markdown"] = fl["markdown"] and not re.search(MARKDOWN, refs[u], re.M)
            um = [unmatched_lines(preds[u], refs[u]) for u in ids]
            ref_boxes = sum(bool(re.search(r"\[[x_]\]", refs[u])) for u in ids)
            box_ok = sum(bool(re.search(r"\[[x_]\]", preds[u])) for u in ids if re.search(r"\[[x_]\]", refs[u]))
            out.append({
                "system": name, "subset": subset, "pages": n,
                "cer_conventions_mean": round(sum(c_conv) / n, 4), "cer_conventions_median": round(c_conv[n // 2], 4),
                "cer_text_mean": round(sum(c_text) / n, 4), "cer_text_median": round(c_text[n // 2], 4),
                "pages_cer_text_gt_0.5": sum(c > 0.5 for c in c_text),
                "markdown_rate": round(sum(f["markdown"] for f in flags) / n, 3),
                "english_marker_rate": round(sum(f["english_marker"] for f in flags) / n, 3),
                "reasoning_rate": round(sum(f["reasoning"] for f in flags) / n, 3),
                "other_marker_rate": round(sum(f["other_marker"] for f in flags) / n, 3),
                "checkbox_pages_ref": ref_boxes,
                "checkbox_convention_kept": round(box_ok / ref_boxes, 3) if ref_boxes else "",
                "loop_rate": round(sum(looped.get(name, {}).get(u, False) for u in ids) / n, 3),
                "hit_max_tokens": sum(capped.get(name, {}).get(u, False) for u in ids),
                "unmatched_line_rate": round(sum(a for a, _ in um) / max(1, sum(b for _, b in um)), 4),
            })
    with CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        if r["subset"] == "all":
            print({k: r[k] for k in ("system", "pages", "cer_conventions_mean", "cer_text_mean", "markdown_rate",
                                     "checkbox_convention_kept", "loop_rate", "unmatched_line_rate")})
    print("wrote", CSV)


if __name__ == "__main__":
    app()
