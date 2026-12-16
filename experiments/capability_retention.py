"""Experiment 1 of BEYOND_TEXT_PLAN.md: does fine-tuning for transcription cost other abilities?

Every model answers the same battery: its family's own test pages, asked for as JSON instead of
plain text; receipts as JSON (CORD v2); questions about documents (DocVQA) and charts (ChartQA);
tables as HTML (PubTabNet). Fine-tuned adapters are compared with the base model they came from.

    python experiments/capability_retention.py fetch        # login/vis node: download the samples
    python experiments/capability_retention.py submit       # one GPU job per model
    python experiments/capability_retention.py run MODEL    # inside a job
    python experiments/capability_retention.py score        # writes experiments/capability_retention.csv
"""

from __future__ import annotations

import io
import json
import random
import re
import sys
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

DATA = ROOT / "data" / "capability"
PRED = ROOT / "experiments" / "predictions" / "capability"
CFG = "experiments/configs"
RUNS = "experiments/runs"
N_BENCH = 100  # items per benchmark task
N_OWN = 30  # pages or lines per own test set
SEED = 0
MAX_SIDE = 1536  # longest image side for benchmark images, as in our transcription configs

app = typer.Typer(add_completion=False)

# Test sets each family was trained for: every model of the family is asked for JSON on all of them.
OWN = {
    "qwen25vl3b": [f"{CFG}/es_handwriting/n0_s1.yaml", f"{CFG}/en_print/n0_s1.yaml", f"{CFG}/cremma_lines/n0_s1.yaml"],
    "churro3b": [f"{CFG}/icelandic_print/churro3b_n0.yaml", f"{CFG}/dutch_archive/churro3b_n0.yaml"],
    "qwen3vl8b": [f"{CFG}/icelandic_print/qwen3vl8b_all.yaml", f"{CFG}/icelandic_lines/qwen3vl8b_n423_oicen519_cw.yaml",
                  f"{CFG}/dutch_archive/qwen3vl8b_n500.yaml"],
}  # fmt: skip

# name: (family, config whose model: block to load, adapter or None)
MODELS = {
    "qwen25vl3b_base": ("qwen25vl3b", f"{CFG}/es_handwriting/n0_s1.yaml", None),
    "qwen25vl3b_es1000": ("qwen25vl3b", f"{CFG}/es_handwriting/n1000_s1.yaml", f"{RUNS}/es_handwriting/n1000_s1/final"),
    "qwen25vl3b_en1000": ("qwen25vl3b", f"{CFG}/en_print/n1000_s1.yaml", f"{RUNS}/en_print/n1000_s1/final"),
    "qwen25vl3b_cremma10000": ("qwen25vl3b", f"{CFG}/cremma_lines/n10000_s1.yaml", f"{RUNS}/cremma_lines/n10000_s1/final"),
    "churro3b_base": ("churro3b", f"{CFG}/dutch_archive/churro3b_n0.yaml", None),
    "churro3b_icelandic": ("churro3b", f"{CFG}/icelandic_print/churro3b_all.yaml", f"{RUNS}/icelandic_print/churro3b_all/final"),
    "churro3b_dutch844": ("churro3b", f"{CFG}/dutch_archive/churro3b_n844_lr5e-4.yaml",
                          f"{RUNS}/dutch_archive/churro3b_n844_lr5e-4/final"),
    # same 844 pages at the usual learning rate: separates learning rate from data in the forgetting result
    "churro3b_dutch844_lr1e-4": ("churro3b", f"{CFG}/dutch_archive/churro3b_n844.yaml",
                                 f"{RUNS}/dutch_archive/churro3b_n844/final"),
    "qwen3vl8b_base": ("qwen3vl8b", f"{CFG}/icelandic_print/qwen3vl8b_all.yaml", None),
    "qwen3vl8b_icelandic": ("qwen3vl8b", f"{CFG}/icelandic_print/qwen3vl8b_all.yaml", f"{RUNS}/icelandic_print/qwen3vl8b_all/final"),
    "qwen3vl8b_oldnorse": ("qwen3vl8b", f"{CFG}/icelandic_lines/qwen3vl8b_n423_oicen519_cw.yaml",
                           f"{RUNS}/icelandic_lines/qwen3vl8b_n423_oicen519_cw/final"),
    "qwen3vl8b_dutch500": ("qwen3vl8b", f"{CFG}/dutch_archive/qwen3vl8b_n500.yaml", f"{RUNS}/dutch_archive/qwen3vl8b_n500/final"),
}  # fmt: skip

PROMPTS = {
    "own_json": 'Transcribe all the text in this image. Return only JSON of the form {"lines": ["...", "..."]}, '
    "with one string for each line of text, in reading order.",
    "cord": 'Read this receipt and return only JSON with this structure: {"menu": [{"nm": "item name", "cnt": '
    '"quantity", "price": "price"}], "total": {"total_price": "total"}}. Copy names and numbers exactly as printed.',
    "table": "Convert the table in this image to HTML. Return only the <table>...</table> element, using "
    "<thead>, <tbody>, <tr> and <td>, with colspan and rowspan where cells span.",
    "docvqa": "{q}\nAnswer with a single word or short phrase from the document.",
    "chartqa": "{q}\nAnswer with a single word or number.",
}
PRED_C = ROOT / "experiments" / "predictions" / "capability_constrained"
CONSTRAINED_TASKS = ("own_json", "cord", "table")  # the format tasks, generated again with the format enforced

# Formats enforced with xgrammar in the constrained pass: the model can only write output in the format.
SCHEMAS = {
    "own_json": {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
                 "required": ["lines"], "additionalProperties": False},
    "cord": {"type": "object", "properties": {
        "menu": {"type": "array", "items": {"type": "object", "properties": {
            "nm": {"type": "string"}, "cnt": {"type": "string"}, "price": {"type": "string"}},
            "required": ["nm", "cnt", "price"], "additionalProperties": False}},
        "total": {"type": "object", "properties": {"total_price": {"type": "string"}},
                  "required": ["total_price"], "additionalProperties": False}},
        "required": ["menu", "total"], "additionalProperties": False},
}  # fmt: skip
TABLE_GRAMMAR = r"""
root ::= "<table>" (thead? tbody | row+) "</table>"
thead ::= "<thead>" row+ "</thead>"
tbody ::= "<tbody>" row+ "</tbody>"
row ::= "<tr>" cell+ "</tr>"
cell ::= "<td" colspan? rowspan? ">" text "</td>"
colspan ::= " colspan=\"" [1-9] [0-9]* "\""
rowspan ::= " rowspan=\"" [1-9] [0-9]* "\""
text ::= [^<>]*
"""

MAX_TOKENS = {"own_plain": 2048, "own_json": 3072, "cord": 768, "table": 2048, "docvqa": 48, "chartqa": 48}

SOURCES = {  # task: (repo, parquet files, how to build an item)
    "docvqa": ("HuggingFaceM4/DocumentVQA", [f"data/validation-0000{i}-of-00017.parquet" for i in range(3)]),
    "chartqa": ("HuggingFaceM4/ChartQA", ["data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet"]),
    "cord": ("naver-clova-ix/cord-v2", ["data/test-00000-of-00001-9c204eb3f4e11791.parquet"]),
    "table": ("apoidea/pubtabnet-html", ["data/validation-00000-of-00001.parquet"]),
}


# ---------------------------------------------------------------- fetch (login node)


@app.command()
def fetch():
    """Download the benchmark samples to data/capability/<task>/ (images + items.jsonl)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    for task, (repo, files) in SOURCES.items():
        rows = []
        for f in files:
            rows += pq.read_table(hf_hub_download(repo, f, repo_type="dataset")).to_pylist()
        if task == "docvqa":  # one question per document, so 100 different pages
            seen, uniq = set(), []
            for r in rows:
                if r["docId"] not in seen:
                    seen.add(r["docId"])
                    uniq.append(r)
            rows = uniq
        if task == "chartqa":
            rows = [r for r in rows if r["human_or_machine"] == 0]  # human-written questions
        random.Random(SEED).shuffle(rows)
        rows = rows[:N_BENCH]
        out = DATA / task
        (out / "images").mkdir(parents=True, exist_ok=True)
        items = []
        for i, r in enumerate(rows):
            img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            path = out / "images" / f"{i:03d}.png"
            img.save(path)
            if task == "docvqa":
                q, ref = r["question"], r["answers"]
            elif task == "chartqa":
                q, ref = r["query"], r["label"]
            elif task == "cord":
                q, ref = None, json.loads(r["ground_truth"])["gt_parse"]
            else:
                q, ref = None, r["html_table"]
            items.append({"id": f"{task}-{i:03d}", "image": str(path.relative_to(ROOT)), "question": q, "reference": ref})
        (out / "items.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
        print(f"{task}: {len(items)} items from {repo}")


# ---------------------------------------------------------------- run (GPU job)


def _bench_items(task):
    from PIL import Image

    for x in map(json.loads, (DATA / task / "items.jsonl").read_text().splitlines()):
        img = Image.open(ROOT / x["image"]).convert("RGB")
        if max(img.size) > MAX_SIDE:
            img.thumbnail((MAX_SIDE, MAX_SIDE))
        prompt = PROMPTS[task].format(q=x["question"]) if x["question"] else PROMPTS[task]
        yield {"task": task, "id": x["id"], "image": img, "prompt": prompt, "reference": x["reference"]}


def _own_items(family):
    from common import load_config
    from data import Formatter, load_splits

    for cfg_path in OWN[family]:
        data_cfg = load_config(ROOT / cfg_path)["data"]
        fmt = Formatter(data_cfg)
        rows = list(load_splits(data_cfg)["test"])
        random.Random(SEED).shuffle(rows)
        name = Path(cfg_path).parent.name
        for i, r in enumerate(rows[:N_OWN]):
            img, ref = fmt.image(r), fmt.response_text(r)
            # The training prompt (plain text) as a baseline, then the same item asked for as JSON.
            yield {"task": "own_plain", "set": name, "id": f"{name}-{i:03d}-plain", "image": img,
                   "prompt": fmt.prompt_text(r), "reference": ref}
            yield {"task": "own_json", "set": name, "id": f"{name}-{i:03d}", "image": img,
                   "prompt": PROMPTS["own_json"], "reference": ref}  # fmt: skip


@app.command()
def run(model: str, batch_size: int = typer.Option(8),
        constrained: bool = typer.Option(False, help="Only the format tasks, with the format enforced (xgrammar)")):
    """Generate every task's answers with one model (run inside a GPU job)."""
    import torch
    from common import go_offline, load_config, load_model_and_processor, render_chat

    go_offline()
    family, cfg_path, adapter = MODELS[model]
    model_cfg = load_config(ROOT / cfg_path)["model"]
    mdl, proc = load_model_and_processor(model_cfg, for_training=False)
    if adapter:
        from peft import PeftModel

        mdl = PeftModel.from_pretrained(mdl, str(ROOT / adapter))
    mdl.eval()
    proc.tokenizer.padding_side = "left"

    out_path = (PRED_C if constrained else PRED) / f"{model}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in out_path.read_text().splitlines()} if out_path.exists() else set()
    items = [x for x in _own_items(family) if x["id"] not in done]
    for task in ("cord", "table", "docvqa", "chartqa"):
        items += [x for x in _bench_items(task) if x["id"] not in done]
    grammars = {}
    if constrained:
        import xgrammar as xgr

        items = [x for x in items if x["task"] in CONSTRAINED_TASKS]
        vocab = mdl.get_output_embeddings().weight.shape[0]
        # Every token that ends generation must be a stop token for the grammar too, or the model can stop
        # mid-string (Qwen stops on both <|im_end|> and <|endoftext|>).
        eos = mdl.generation_config.eos_token_id
        stops = sorted({*(eos if isinstance(eos, list) else [eos]), proc.tokenizer.eos_token_id} - {None})
        info = xgr.TokenizerInfo.from_huggingface(proc.tokenizer, vocab_size=vocab, stop_token_ids=stops)
        compiler = xgr.GrammarCompiler(info)
        grammars = {t: compiler.compile_json_schema(json.dumps(sc)) for t, sc in SCHEMAS.items()}
        grammars["table"] = compiler.compile_grammar(TABLE_GRAMMAR)
    print(f"{model}: {len(items)} items to generate ({len(done)} done)")

    with out_path.open("a") as f:
        for task in dict.fromkeys(x["task"] for x in items):
            todo = [x for x in items if x["task"] == task]
            bs = batch_size if MAX_TOKENS[task] <= 768 else max(1, batch_size // 2)
            for i in range(0, len(todo), bs):
                batch = todo[i : i + bs]
                # An empty prompt (CHURRO's training format) sends the image alone.
                msgs = [[{"role": "user", "content": [{"type": "image"}]
                          + ([{"type": "text", "text": x["prompt"]}] if x["prompt"] else [])}] for x in batch]  # fmt: skip
                texts = [render_chat(proc, m, add_generation_prompt=True) for m in msgs]
                inputs = proc(text=texts, images=[[x["image"]] for x in batch], return_tensors="pt", padding=True)
                inputs = inputs.to(mdl.device)
                with torch.no_grad():
                    extra = {}
                    if task in grammars:  # a fresh processor per batch: it keeps one matcher per sequence
                        import xgrammar as xgr

                        extra["logits_processor"] = [xgr.contrib.hf.LogitsProcessor(grammars[task])]
                    gen = mdl.generate(**inputs, max_new_tokens=MAX_TOKENS[task], do_sample=False, **extra)
                gen = gen[:, inputs["input_ids"].shape[1] :]
                pad = proc.tokenizer.pad_token_id
                for x, g, t in zip(batch, gen, proc.batch_decode(gen, skip_special_tokens=True)):
                    t = re.sub(r"^\s*<think>.*?</think>", "", t, count=1, flags=re.S).strip()
                    rec = {k: x[k] for k in ("task", "id", "reference")} | {"set": x.get("set"), "pred": t,
                           "n_tokens": int((g != pad).sum()), "max_tokens": MAX_TOKENS[task]}  # fmt: skip
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            print(f"  {task}: {len(todo)} done")


@app.command()
def submit(only: str = typer.Option("", help="comma-separated model names"), dry_run: bool = False,
           constrained: bool = typer.Option(False, help="The constrained pass (format tasks only)")):
    """One job per model (resumable: rerunning skips answers already written)."""
    import subprocess

    from learning_curves import _sbatch

    queued = set(subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True).stdout.split())
    for name, (family, _, adapter) in MODELS.items():
        job = f"cap-{'c-' if constrained else ''}{name}"
        if (only and name not in only.split(",")) or job in queued:
            continue
        if adapter and not (ROOT / adapter).exists():
            print(f"skip {name}: no adapter yet ({adapter})")
            continue
        lane = ["--time=03:00:00"] if family == "qwen3vl8b" else ["--time=02:00:00"]
        bs = "4" if family == "qwen3vl8b" else "8"
        if constrained:
            lane = ["--time=02:00:00"] if family == "qwen3vl8b" else ["--time=01:30:00"]
        _sbatch([f"--job-name={job}", "--gres=gpu:1", "--constraint=gpu80", "--mem=64G", *lane,
                 f"--chdir={ROOT}", "--output=logs/%x-%j.out", "--wrap",
                 f"source ./job_env.sh && python experiments/capability_retention.py run {name} --batch-size {bs}" + (" --constrained" if constrained else "")],
                dry_run)  # fmt: skip


# ---------------------------------------------------------------- score (CPU)


def _strip_fences(s):
    m = re.search(r"```(?:json|html)?\s*(.*?)```", s, re.S)
    return m.group(1).strip() if m else s.strip()


def _parse_json(s):
    """(strict, lenient): strict = the whole answer (after code fences) is JSON; lenient = first {...} block."""
    body = _strip_fences(s)
    try:
        return json.loads(body), json.loads(body)
    except ValueError:
        pass
    m = re.search(r"\{.*\}", body, re.S)
    if m:
        try:
            return None, json.loads(m.group(0))
        except ValueError:
            pass
    return None, None


def _norm(v):
    return re.sub(r"\s+", "", str(v)).lower()


def _receipt_fields(d):
    """Multiset of (field, value) pairs for menu name/count/price and the total, from CORD-style JSON."""
    out = []
    if not isinstance(d, dict):
        return out
    menu = d.get("menu") or []
    for it in menu if isinstance(menu, list) else [menu]:
        if isinstance(it, dict):
            out += [(k, _norm(it[k])) for k in ("nm", "cnt", "price") if it.get(k) not in (None, "")]
    total = d.get("total")
    if isinstance(total, dict) and total.get("total_price") not in (None, ""):
        out.append(("total_price", _norm(total["total_price"])))
    return out


def _f1(pred, ref):
    from collections import Counter

    p, r = Counter(pred), Counter(ref)
    tp = sum((p & r).values())
    if not p or not r:
        return 0.0 if (p or r) else 1.0
    prec, rec = tp / sum(p.values()), tp / sum(r.values())
    return 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)


def _anls(pred, answers, tau=0.5):
    from rapidfuzz.distance import Levenshtein

    p = " ".join(pred.lower().split())
    best = 0.0
    for a in answers:
        a = " ".join(a.lower().split())
        d = Levenshtein.normalized_distance(p, a)
        best = max(best, 1 - d if d < tau else 0.0)
    return best


def _table_tree(html, content=True):
    from apted.helpers import Tree
    from lxml import html as lh

    class Node(Tree):
        def __init__(self, tag, colspan=1, rowspan=1, text="", children=()):
            self.tag, self.colspan, self.rowspan, self.text, self.children = tag, colspan, rowspan, text, list(children)

    m = re.search(r"<table.*?</table>", html, re.S | re.I)
    if not m:
        return None, 0
    try:
        root = lh.fromstring(m.group(0))
    except Exception:  # noqa: BLE001 - unparseable output counts as no table
        return None, 0
    count = 0

    def build(el):
        nonlocal count
        count += 1
        tag = "td" if el.tag == "th" else el.tag
        if tag == "td":
            return Node("td", int(el.get("colspan", 1) or 1), int(el.get("rowspan", 1) or 1),
                        " ".join(el.text_content().split()) if content else "")  # fmt: skip
        return Node(tag, children=[build(c) for c in el if isinstance(c.tag, str) and c.tag in
                                   ("thead", "tbody", "tr", "td", "th")])  # fmt: skip

    return build(root), count


def _teds(pred_html, ref_html, content=True):
    from apted import APTED, Config
    from rapidfuzz.distance import Levenshtein

    class Cfg(Config):
        def rename(self, a, b):
            if (a.tag, a.colspan, a.rowspan) != (b.tag, b.colspan, b.rowspan):
                return 1.0
            return Levenshtein.normalized_distance(a.text, b.text) if a.tag == "td" and content else 0.0

        def children(self, node):
            return node.children

    p, n_p = _table_tree(pred_html, content)
    r, n_r = _table_tree(ref_html, content)
    if p is None or r is None:
        return 0.0
    return max(0.0, 1 - APTED(p, r, Cfg()).compute_edit_distance() / max(n_p, n_r))


@app.command()
def score(out: Path = typer.Option(None, help="default: experiments/capability_retention[_constrained].csv"),
          constrained: bool = typer.Option(False, help="Score the constrained pass")):
    """Score every model's answers; one row per model and task (own_json also per test set)."""
    out = out or ROOT / "experiments" / f"capability_retention{'_constrained' if constrained else ''}.csv"
    import pandas as pd
    from churro import to_text
    from predict import cer, relaxed_match

    rows = []
    for name in MODELS:
        path = (PRED_C if constrained else PRED) / f"{name}.jsonl"
        if not path.exists():
            continue
        for x in map(json.loads, path.read_text().splitlines()):
            r = {"model": name, "family": MODELS[name][0], "task": x["task"], "set": x.get("set") or x["task"],
                 "truncated": x["n_tokens"] >= x["max_tokens"]}  # fmt: skip
            pred = x["pred"]
            if x["task"] == "own_json":
                strict, lenient = _parse_json(pred)
                lines = (lenient or {}).get("lines") if isinstance(lenient, dict) else None
                ok = isinstance(lines, list) and all(isinstance(s, str) for s in lines)
                text = "\n".join(lines) if ok else (to_text(pred) if pred.startswith("<HistoricalDocument") else pred)
                r |= {"json_strict": strict is not None and ok, "json_lenient": ok,
                      "ignored_format": "{" not in pred, "cer": min(cer(text, x["reference"]), 1.0)}  # fmt: skip
            elif x["task"] == "own_plain":
                text = to_text(pred) if pred.startswith("<HistoricalDocument") else pred
                r |= {"cer": min(cer(text, x["reference"]), 1.0)}
            elif x["task"] == "cord":
                strict, lenient = _parse_json(pred)
                r |= {"json_strict": strict is not None, "json_lenient": lenient is not None,
                      "field_f1": _f1(_receipt_fields(lenient), _receipt_fields(x["reference"]))}  # fmt: skip
            elif x["task"] == "table":
                r |= {"has_table": _table_tree(pred)[0] is not None, "teds": _teds(pred, x["reference"]),
                      "teds_struct": _teds(pred, x["reference"], content=False)}  # fmt: skip
            elif x["task"] == "docvqa":
                r |= {"anls": _anls(pred, x["reference"])}
            else:
                r |= {"relaxed": relaxed_match(pred, x["reference"][0])}
            rows.append(r)
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("model", "family", "task", "set")]
    summary = df.groupby(["family", "model", "task", "set"], sort=False)[num].mean().reset_index()
    summary.insert(4, "n", df.groupby(["family", "model", "task", "set"], sort=False).size().values)
    summary.to_csv(out, index=False, float_format="%.3f")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    app()
