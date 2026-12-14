"""Transcribe a test split with API models (Princeton AI Sandbox via Portkey), scored like predict.py.

No fine-tuning: this shows whether a frontier model would be a better choice than training your own.
Runs on a vis or login node (needs internet, no GPU). The key is read from .env (AI_SANDBOX_KEY).

    python api_predict.py run experiments/configs/es_handwriting/n0_s1.yaml \
        --model claude-opus-5-5 --model gpt-6.2-sol --model gemini-3.1-pro-preview --shots 0 --shots 3

Each test item is sent to every model at the same time, and all zero-shot items are done before
any few-shot item, so if the budget runs out every model has results for the same items.
Output: experiments/predictions/api/<task>/<model>__k<shots>.jsonl (+ .summary.json), the same
record format as predict.py. Re-running resumes: items already in the file are skipped.

Only send data you may share with the API provider: check the material's rights and the
Sandbox's data terms first.
"""

from __future__ import annotations

import base64
import io
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import typer

from common import go_offline, load_config
from data import Formatter, load_splits
from predict import cer, exact_match, looks_like_loop, nls

app = typer.Typer(add_completion=False)
OUT = Path("experiments/predictions/api")
# Added for API models only: they otherwise tend to wrap the answer in commentary or code fences.
SYSTEM = "Output only the transcription: no commentary, no explanations, no code fences."
QUOTA_WORDS = ("quota", "budget", "insufficient", "exceeded your", "billing", "credit")


class QuotaExhausted(RuntimeError):
    pass


def _key() -> str:
    for line in Path(".env").read_text().splitlines():
        k, _, v = line.strip().partition("=")
        if k.strip() == "AI_SANDBOX_KEY":
            return v.strip().strip("'\"")
    raise SystemExit("AI_SANDBOX_KEY not found in .env")


def _data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _user(formatter: Formatter, row: dict) -> list[dict]:
    return [{"type": "text", "text": formatter.prompt_text(row)},
            {"type": "image_url", "image_url": {"url": _data_url(formatter.image(row))}}]


def build_messages(formatter: Formatter, row: dict, shots: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM + (f"\n\n{formatter.system_prompt}" if formatter.system_prompt else "")}]
    for ex in shots:  # few-shot: example image + its ground-truth transcription
        messages.append({"role": "user", "content": _user(formatter, ex)})
        messages.append({"role": "assistant", "content": formatter.response_text(ex)})
    messages.append({"role": "user", "content": _user(formatter, row)})
    return messages


def _clean(text: str) -> str:
    text = (text or "").strip()
    fence = re.fullmatch(r"```[\w-]*\n(.*?)\n?```", text, flags=re.S)
    return fence.group(1).strip() if fence else text


def call(client, model: str, messages: list[dict], max_tokens: int, tries: int = 6) -> dict:
    kwargs = {"model": model, "messages": messages}
    if model.startswith("gpt"):
        kwargs |= {"max_completion_tokens": max_tokens, "reasoning_effort": "low"}
    elif model.startswith("gemini"):
        kwargs |= {"max_tokens": max_tokens, "reasoning_effort": "low", "temperature": 0}
    else:
        kwargs |= {"max_tokens": max_tokens}  # claude-opus-5-5 rejects temperature
    for attempt in range(tries):
        t = time.time()
        try:
            r = client.chat.completions.create(**kwargs)
            u = r.usage
            details = getattr(u, "completion_tokens_details", None)
            return {"text": r.choices[0].message.content or "", "finish": r.choices[0].finish_reason,
                    "input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens,
                    "reasoning_tokens": getattr(details, "reasoning_tokens", None) or 0,
                    "latency": round(time.time() - t, 2)}  # fmt: skip
        except Exception as e:  # noqa: BLE001 - provider errors come in many types
            msg = str(e)
            status = getattr(e, "status_code", None)
            if status in (401, 402, 403) or any(w in msg.lower() for w in QUOTA_WORDS):
                raise QuotaExhausted(f"{model}: {msg[:300]}") from e
            if status == 400:  # bad request (e.g. content refused): record it, don't retry
                return {"text": "", "error": msg[:300], "input_tokens": 0, "output_tokens": 0,
                        "reasoning_tokens": 0, "latency": round(time.time() - t, 2)}  # fmt: skip
            if attempt == tries - 1:
                return {"text": "", "error": msg[:300], "input_tokens": 0, "output_tokens": 0,
                        "reasoning_tokens": 0, "latency": round(time.time() - t, 2)}  # fmt: skip
            time.sleep(min(60, 2 ** attempt * 3))
    raise AssertionError


def _data_folders(data_cfg: dict) -> list[Path]:
    blocks = [data_cfg, *(data_cfg.get("sources") or [])]
    return [Path(b[k]) for b in blocks for k in ("path", "image_path") if b.get(k)]


def api_block_reason(cfg: dict) -> str | None:
    """Why this config's images must not be sent to an outside API, or None if they may be.

    Blocked: `api_allowed: false` in the config, or a file named NO_API in any data folder (or a
    folder above it). `api_allowed: true` overrides a NO_API file, once you have checked the
    rights yourself."""
    allowed = cfg.get("api_allowed")
    if allowed is False:
        return "the config says api_allowed: false"
    if allowed is True:
        return None
    for folder in _data_folders(cfg["data"]):
        for d in [folder.resolve(), *folder.resolve().parents]:
            if (d / "NO_API").exists():
                return f"{d / 'NO_API'} marks this data as not for outside APIs"
    return None


def _sample(n: int, limit: int | None, seed: int = 0) -> list[int]:
    idx = list(range(n))
    if limit and limit < n:
        idx = sorted(random.Random(seed).sample(idx, limit))
    return idx


def _records(path: Path) -> list[dict]:
    """Records in a predictions file; if an item was redone, only its latest record counts."""
    if not path.exists():
        return []
    latest = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["index"]] = r
    return [latest[i] for i in sorted(latest)]


def _done(path: Path, redo_capped: bool = False) -> set[int]:
    return {r["index"] for r in _records(path)
            if not (redo_capped and (r["hit_max_new_tokens"] or not r["prediction"]))}


def summarize(path: Path, model: str, config: str, shots: int, max_tokens: int) -> dict:
    recs = _records(path)
    ref_chars = [max(len(r["reference"]), 1) for r in recs]
    cers = sorted(r["cer"] for r in recs)
    summary = {
        "config": config, "model": model, "shots": shots, "examples": len(recs), "max_tokens": max_tokens,
        "cer": sum(r["cer"] * n for r, n in zip(recs, ref_chars)) / sum(ref_chars),
        "cer_median": cers[len(cers) // 2], "nls": sum(r["nls"] for r in recs) / len(recs),
        "errors": sum(bool(r.get("error")) for r in recs), "empty": sum(not r["prediction"] for r in recs),
        "hit_max_new_tokens": sum(r["hit_max_new_tokens"] for r in recs), "loops": sum(r["loop"] for r in recs),
        "input_tokens": sum(r["input_tokens"] for r in recs), "output_tokens": sum(r["output_tokens"] for r in recs),
        "reasoning_tokens": sum(r["reasoning_tokens"] for r in recs),
        "seconds_per_example": round(sum(r["latency"] for r in recs) / len(recs), 2),
        "indices": [r["index"] for r in recs],
    }  # fmt: skip
    path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


@app.callback()
def main():
    """Score frontier API models on a config's test split."""


@app.command()
def run(
    configs: list[Path] = typer.Argument(..., help="Test-set configs (their test split is used)"),
    model: list[str] = typer.Option(..., help="API model name; repeat for several"),
    shots: list[int] = typer.Option([0], help="Few-shot examples from the train split; repeat, e.g. --shots 0 --shots 3"),
    limit: list[str] = typer.Option([], help="Sample size per config, by file or folder name, e.g. my_pages=50"),
    workers: int = typer.Option(3, help="Items in flight at once (each goes to every model)"),
    out: Path = typer.Option(OUT, help="Output folder"),
    max_tokens: int = typer.Option(None, help="Output token limit (default 4096 for pages, 1024 for lines)"),
    redo_capped: bool = typer.Option(False, help="Send again the items that hit the token limit or came back empty"),
):
    go_offline()
    blocked = {c: r for c in configs if (r := api_block_reason(load_config(c)))}
    if blocked:  # check every config before sending anything
        for c, r in blocked.items():
            print(f"Not sending {c} to an API: {r}.")
        raise typer.Exit(1)
    from portkey_ai import Portkey

    client = Portkey(api_key=_key())
    limits = dict(item.split("=") for item in limit)
    tasks = []
    for config in configs:
        cfg = load_config(config)
        name = config.parent.name
        formatter = Formatter(cfg["data"])
        splits = load_splits(cfg["data"])
        test, train = splits[cfg["data"].get("test_split", "test")], splits.get(cfg["data"].get("train_split", "train"))
        unit_lines = cfg["data"].get("unit") == "line"
        limit_tokens = max_tokens or (1024 if unit_lines else 4096)  # room for low-effort reasoning before the answer
        answer_cap = cfg.get("predict", {}).get("max_new_tokens", 512)  # what the open models were allowed
        shot_rows = [train[i] for i in random.Random(0).sample(range(len(train)), max(shots))] if max(shots) else []
        n = limits.get(config.stem, limits.get(name))  # the config's file name, or its folder's
        for i in _sample(len(test), int(n) if n else None):
            tasks.append(dict(task=name, config=str(config), formatter=formatter, row_index=i, test=test,
                              shot_rows=shot_rows, max_tokens=limit_tokens, answer_cap=answer_cap))  # fmt: skip
    # zero-shot first, then few-shot; within each, interleave the tasks item by item
    by_task: dict[str, list] = {}
    for t in tasks:
        by_task.setdefault(t["task"], []).append(t)
    order = []
    for k in sorted(shots):
        queues = [list(q) for q in by_task.values()]
        while any(queues):
            for q in queues:
                if q:
                    order.append((k, q.pop(0)))

    lock, stop = threading.Lock(), threading.Event()
    paths = {(t["task"], m, k): out / t["task"] / f"{m}__k{k}.jsonl" for t in tasks for m in model for k in shots}
    done = {key: _done(p, redo_capped) for key, p in paths.items()}
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    progress = {"n": 0, "total": len(order)}

    def one(k: int, t: dict, m: str):
        key = (t["task"], m, k)
        if t["row_index"] in done[key] or stop.is_set():
            return
        row = t["test"][t["row_index"]]
        f = t["formatter"]
        try:
            res = call(client, m, build_messages(f, row, t["shot_rows"][:k]), t["max_tokens"])
        except QuotaExhausted as e:
            print(f"\nSTOPPING: {e}", flush=True)
            stop.set()
            return
        from churro import to_text

        pred, ref = to_text(_clean(res["text"])), to_text(f.response_text(row))
        capped = res.get("finish") in ("length", "max_tokens", "MAX_TOKENS") or (
            res["output_tokens"] - res["reasoning_tokens"] >= t["max_tokens"])
        rec = {"index": t["row_index"], "prediction": pred, "reference": ref, "prompt": f.prompt_text(row),
               "exact_match": exact_match(pred, ref), "relaxed_match": 0.0, "cer": cer(pred, ref), "nls": nls(pred, ref),
               "hit_max_new_tokens": capped, "loop": capped and looks_like_loop(pred), "shots": k,
               "max_tokens": t["max_tokens"]} | {
               x: res.get(x) for x in ("input_tokens", "output_tokens", "reasoning_tokens", "latency", "finish", "error")}  # fmt: skip
        with lock:
            with paths[key].open("a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def item(k: int, t: dict):
        if stop.is_set():
            return
        with ThreadPoolExecutor(len(model)) as pool:  # the same item to every model at once
            list(pool.map(lambda m: one(k, t, m), model))
        with lock:
            progress["n"] += 1
            if progress["n"] % 10 == 0 or progress["n"] == progress["total"]:
                print(f"{progress['n']}/{progress['total']} items ({t['task']}, k={k})", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda kt: item(*kt), order))

    print()
    for (task, m, k), p in sorted(paths.items()):
        if p.exists() and p.stat().st_size:
            t = next(t for t in tasks if t["task"] == task)
            s = summarize(p, m, t["config"], k, t["max_tokens"])
            print(f"{task:15s} {m:24s} k={k}  n={s['examples']:4d}  CER {s['cer']:.4f} (median {s['cer_median']:.4f})"
                  f"  in/out/reason tok {s['input_tokens']}/{s['output_tokens']}/{s['reasoning_tokens']}"
                  f"  errors {s['errors']}  empty {s['empty']}  capped {s['hit_max_new_tokens']}")
    if stop.is_set():
        raise SystemExit("Stopped early (quota/auth). Results so far are saved; re-run to resume.")


if __name__ == "__main__":
    app()
