"""Experiment 3: reading GAM forms into JSON (see experiments/BEYOND_TEXT_PLAN.md).

The GAM records hold personal information. Images, training data, predictions, adapters and Slurm logs are
written under GAM_RUNS, a group-only folder outside this repository; only aggregate numbers come back here.

    python experiments/gam_forms.py build      # CPU Slurm job: images + metadata.jsonl in GAM_RUNS
    python experiments/gam_forms.py configs    # training configs (paths only)
    python experiments/gam_forms.py submit     # train + predict jobs
    python experiments/gam_forms.py score      # aggregates -> experiments/gam_forms.csv

Task: a form page in, JSON out: every printed question with its number, the printed options that are marked,
and what was written in the answer. References are the project's form answers (form_answer in gam_db): each
question was read up to four times by Qwen3.6-27B (from the transcription, from the image, and re-reads), and
an answer counts as agreed when the reads agree. These are machine references, not hand checks: scores
measure agreement with that consensus.

Training uses pages whose answers are all agreed. Test pages are all form pages of held-out folders (the 8
public cases always among them), scored on their agreed answers only.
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
import unicodedata
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from gam_transcription import GAM_DB, GAM_IMAGES, GAM_SHARDS, PUBLIC  # noqa: E402

GAM_RUNS = Path("/scratch/gpfs/MM4/apjanco/gam_db/runs/trl/exp3")
DATA = GAM_RUNS / "data"
CONFIGS = ROOT / "experiments/configs/gam_forms"
CSV = ROOT / "experiments/gam_forms.csv"
AGREED = {"acuerdo", "acuerdo_posicional", "acuerdo_2de3", "sin_opciones_impresas"}
N_TEST_PAGES, N_EVAL_PAGES, SEED, STORE_SIDE = 300, 60, 0, 1536

PROMPT = """Esta página es un formulario. Para cada pregunta impresa, en el orden de la página, devuelve:
- "numero": el número impreso de la pregunta, o "" si no tiene;
- "pregunta": el texto impreso de la pregunta;
- "marcadas": la lista de opciones impresas que están marcadas (con x, ✓, una raya, subrayadas o en un círculo), o [] si ninguna;
- "escrito": lo que se escribió a mano o a máquina como respuesta, o "" si nada.

Responde solo con JSON: {"respuestas": [{"numero": "", "pregunta": "", "marcadas": [], "escrito": ""}]}"""

app = typer.Typer(add_completion=False)


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def _answers():
    db = sqlite3.connect(f"file:{GAM_DB}?mode=ro", uri=True)
    q = """SELECT a.page_uuid, a.folder_id, coalesce(a.numero, ''), coalesce(a.question_text, ''),
                  a.marked_json, coalesce(a.written_answer, ''), a.status, a.answer_id
           FROM form_answer a JOIN page p USING (page_uuid)
           WHERE p.duplicate_of IS NULL AND a.page_key_ambiguous = 0
           ORDER BY a.page_uuid, a.answer_id"""
    pages = collections.defaultdict(list)
    for uuid, folder, num, qtext, marked, written, status, _ in db.execute(q):
        try:
            marked = [str(m) for m in (json.loads(marked) if marked else []) or []]
        except ValueError:
            marked = []
        pages[uuid].append({"folder": folder, "numero": num.strip(), "pregunta": qtext.strip(),
                            "marcadas": marked, "escrito": written.strip(), "agreed": status in AGREED})
    return pages


def _target(answers):
    return json.dumps({"respuestas": [{k: a[k] for k in ("numero", "pregunta", "marcadas", "escrito")}
                                      for a in answers]}, ensure_ascii=False)


def _split(pages):
    by_folder = collections.defaultdict(list)
    for uuid, ans in pages.items():
        by_folder[ans[0]["folder"]].append(uuid)
    others = sorted(f for f in by_folder if f not in PUBLIC)
    random.Random(SEED).shuffle(others)
    split_of = {f: "test" for f in PUBLIC if f in by_folder}
    n_test = sum(len(by_folder[f]) for f in split_of)
    n_eval = 0
    for f in others:
        if n_test < N_TEST_PAGES:
            split_of[f], n_test = "test", n_test + len(by_folder[f])
        elif n_eval < N_EVAL_PAGES:
            split_of[f], n_eval = "eval", n_eval + len(by_folder[f])
        else:
            split_of[f] = "train"
    rows = []
    for uuid, ans in pages.items():
        s = split_of[ans[0]["folder"]]
        all_agreed = all(a["agreed"] for a in ans)
        if s != "test" and not all_agreed:  # train and eval only on fully agreed pages
            continue
        rows.append({"uuid": uuid, "folder": ans[0]["folder"], "split": s, "public": ans[0]["folder"] in PUBLIC,
                     "answers": ans})
    return rows


@app.command()
def build(local: bool = typer.Option(False, help="Run here instead of submitting a CPU job")):
    """Extract page images and write metadata.jsonl (group-only folder)."""
    if not local:
        (GAM_RUNS / "logs").mkdir(parents=True, exist_ok=True)
        _sbatch(["--job-name=gam3-build", "--cpus-per-task=4", "--mem=32G", "--time=02:00:00",
                 f"--output={GAM_RUNS}/logs/%x-%j.out"], "python experiments/gam_forms.py build --local", gpu=False)
        return
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    os.umask(0o007)
    rows = _split(_answers())
    shards = json.loads(GAM_SHARDS.read_text())
    want = collections.defaultdict(set)
    for r in rows:
        want[shards[r["uuid"]]].add(r["uuid"])
    img_dir = DATA / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i, (shard, uuids) in enumerate(sorted(want.items())):
        todo = {u for u in uuids if not (img_dir / f"{u}.jpg").exists()}
        if todo:
            t = pq.read_table(GAM_IMAGES / shard, columns=["uuid", "image"])
            for u, im in zip(t.column("uuid").to_pylist(), t.column("image").to_pylist()):
                if u in todo:
                    img = Image.open(io.BytesIO(im["bytes"])).convert("RGB")
                    img.thumbnail((STORE_SIDE, STORE_SIDE), Image.LANCZOS)
                    img.save(img_dir / f"{u}.jpg", quality=92)
        if (i + 1) % 20 == 0:
            print(f"shard {i + 1}/{len(want)}", flush=True)
    with (DATA / "metadata.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({"file_name": f"images/{r['uuid']}.jpg", "example_id": r["uuid"], "split": r["split"],
                                "response": _target(r["answers"]), "prompt": PROMPT}, ensure_ascii=False) + "\n")
    with (DATA / "pages.jsonl").open("w") as f:  # side table for scoring
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = collections.Counter((r["split"], r["public"]) for r in rows)
    agreed = collections.Counter(r["split"] for r in rows for a in r["answers"] if a["agreed"])
    print("pages by (split, public):", dict(c), "| agreed answers by split:", dict(agreed))


# --------------------------------------------------------------------------- #
# configs and submit
# --------------------------------------------------------------------------- #
CONDITIONS = {  # name -> (training pages, 0 = untrained; None = all)
    "qwen3vl8b_n0": 0,
    "qwen3vl8b_n250": 250,
    "qwen3vl8b_n1000": 1000,
    "qwen3vl8b_nall": None,
}


@app.command()
def configs():
    import yaml

    CONFIGS.mkdir(parents=True, exist_ok=True)
    for name, n in CONDITIONS.items():
        data = {"source": "folder", "path": str(DATA), "max_image_size": 1536, "subset_seed": 1}
        if n:
            data["max_train_samples"] = n
        cfg = {
            "model": {"name": "Qwen/Qwen3-VL-8B-Instruct", "quantization": "none",
                      "chat_template_kwargs": {"enable_thinking": False}},
            "data": data,
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "preset:language+vision_mlp"},
            "training": {"output_dir": str(GAM_RUNS / "runs" / name), "num_train_epochs": 3 if n else 2,
                         "learning_rate": 1e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0.05,
                         "logging_steps": 10, "save_strategy": "no", "dataloader_num_workers": 4,
                         "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8},
            "predict": {"max_new_tokens": 2048, "retry_loops": {"no_repeat_ngram_size": 12}},
        }
        (CONFIGS / f"{name}.yaml").write_text(
            "# Experiment 3 (GAM forms). Data and outputs live in the group-only gam_db folder, never in this repo.\n"
            + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        print("wrote", CONFIGS / f"{name}.yaml")


def _sbatch(opts: list[str], cmd: str, gpu: bool = True) -> str:
    env = "source ./job_env.sh" if gpu else "source .venv/bin/activate"
    args = ["sbatch", "--parsable", f"--chdir={ROOT}", *opts, "--wrap", f"umask 007 && {env} && {cmd}"]
    jid = subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()
    print(f"submitted {jid}: {opts[0]}")
    return jid


def _pred_path(name: str) -> Path:
    return GAM_RUNS / "predictions" / f"{name}.jsonl"


@app.command()
def submit(only: list[str] = typer.Option(None), predict_only: bool = False):
    (GAM_RUNS / "logs").mkdir(parents=True, exist_ok=True)
    (GAM_RUNS / "predictions").mkdir(parents=True, exist_ok=True)
    for name, n in CONDITIONS.items():
        if only and name not in only:
            continue
        cfg = CONFIGS / f"{name}.yaml"
        common = ["--gres=gpu:1", "--constraint=gpu80", "--mem=64G", f"--output={GAM_RUNS}/logs/%x-%j.out"]
        dep = []
        if n != 0 and not predict_only:
            hours = {250: 2, 1000: 4}.get(n, 8)
            jid = _sbatch([f"--job-name=gam3-train-{name}", *common, f"--time={hours}:00:00"], f"python train.py {cfg}")
            dep = [f"--dependency=afterok:{jid}"]
        how = "--no-adapter" if n == 0 else f"--adapter {GAM_RUNS / 'runs' / name / 'final'}"
        _sbatch([f"--job-name=gam3-pred-{name}", *common, "--time=3:00:00", *dep],
                f"python predict.py {cfg} {how} --split test --batch-size 8 --out {_pred_path(name)}")


# --------------------------------------------------------------------------- #
# score
# --------------------------------------------------------------------------- #
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w ]+", " ", s).split())


def _parse(pred: str):
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", pred.strip())
    try:
        d = json.loads(body)
        strict = True
    except ValueError:
        m = re.search(r"\{.*\}", body, re.S)
        try:
            d, strict = json.loads(m.group(0)), False
        except (AttributeError, ValueError):
            return None, False
    ans = d.get("respuestas") if isinstance(d, dict) else None
    if not isinstance(ans, list):
        return None, strict
    out = []
    for a in ans:
        if isinstance(a, dict):
            marks = a.get("marcadas") or []
            out.append({"numero": str(a.get("numero", "")).strip(), "pregunta": str(a.get("pregunta", "")),
                        "marcadas": [str(m) for m in (marks if isinstance(marks, list) else [marks])],
                        "escrito": str(a.get("escrito", "") or "")})
    return out, strict


def _align(pred, ref):
    """Match each reference question to at most one predicted question: by printed number when both have
    one and it is unique, else by the closest question text (similarity >= 60)."""
    from rapidfuzz import fuzz

    used, pairs = set(), []
    pnum = collections.Counter(p["numero"] for p in pred if p["numero"])
    for i, r in enumerate(ref):
        best, best_s = None, 0
        for j, p in enumerate(pred):
            if j in used:
                continue
            if r["numero"] and p["numero"] == r["numero"] and pnum[p["numero"]] == 1:
                s = 100 + fuzz.ratio(_norm(p["pregunta"]), _norm(r["pregunta"]))
            else:
                s = fuzz.token_set_ratio(_norm(p["pregunta"]), _norm(r["pregunta"]))
            if s > best_s:
                best, best_s = j, s
        if best is not None and best_s >= 60:
            used.add(best)
            pairs.append((i, best))
    return dict(pairs)


@app.command()
def score():
    import csv

    from predict import cer

    pages = [json.loads(l) for l in (DATA / "pages.jsonl").open()]
    test = [p for p in pages if p["split"] == "test"]
    out = []
    for name in CONDITIONS:
        f = _pred_path(name)
        if not f.exists():
            continue
        recs = {r["index"]: r for r in map(json.loads, f.open())}
        for subset in ("all", "public", "other"):
            n_pages = valid = strict_n = 0
            n_ref = found = 0
            marks_exact = marks_total = 0
            tp = fp = fn = 0
            w_cer, w_exact = [], 0
            for i, p in enumerate(test):
                if i not in recs or (subset != "all" and p["public"] != (subset == "public")):
                    continue
                n_pages += 1
                pred, strict = _parse(recs[i]["prediction"])
                valid += pred is not None
                strict_n += strict and pred is not None
                pred = pred or []
                ref = p["answers"]
                match = _align(pred, ref)
                for k, r in enumerate(ref):
                    if not r["agreed"]:
                        continue
                    n_ref += 1
                    j = match.get(k)
                    found += j is not None
                    pm = {_norm(m) for m in pred[j]["marcadas"]} if j is not None else set()
                    rm = {_norm(m) for m in r["marcadas"]}
                    if rm or (j is not None and pm):
                        marks_total += 1
                        marks_exact += pm == rm
                    tp, fp, fn = tp + len(pm & rm), fp + len(pm - rm), fn + len(rm - pm)
                    if r["escrito"]:
                        pw = pred[j]["escrito"] if j is not None else ""
                        w_cer.append(min(1.0, cer(_norm(pw), _norm(r["escrito"]))))
                        w_exact += _norm(pw) == _norm(r["escrito"])
            if not n_pages:
                continue
            prec = tp / (tp + fp) if tp + fp else 0
            rec = tp / (tp + fn) if tp + fn else 0
            out.append({
                "system": name, "subset": subset, "pages": n_pages, "agreed_answers": n_ref,
                "json_valid": round(valid / n_pages, 3), "json_strict": round(strict_n / n_pages, 3),
                "questions_found": round(found / n_ref, 3) if n_ref else "",
                "marks_exact": round(marks_exact / marks_total, 3) if marks_total else "",
                "marks_precision": round(prec, 3), "marks_recall": round(rec, 3),
                "marks_f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0,
                "written_answers": len(w_cer),
                "written_exact": round(w_exact / len(w_cer), 3) if w_cer else "",
                "written_cer_mean": round(sum(w_cer) / len(w_cer), 3) if w_cer else "",
                "hit_max_tokens": sum(recs[i]["hit_max_new_tokens"] for i, p in enumerate(test) if i in recs
                                      and (subset == "all" or p["public"] == (subset == "public"))),
            })
    with CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)
    print("wrote", CSV)


if __name__ == "__main__":
    app()
