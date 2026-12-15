"""Count plausible-word substitutions with misnomer (https://github.com/apjanco/misnomer).

CER counts every wrong character the same. A model that writes "house" for "horse"
makes a different kind of error from one that writes "hcrse": the first reads well and
is easy to miss when checking. misnomer aligns prediction and reference word by word
and labels each substitution SEMANTIC (close in meaning, likely to pass review) or
OBVIOUS, using a small language model and a sentence embedder.

Run on a GPU node (sbatch experiments/semantic_errors.slurm FILE...), not a login node.

    python experiments/semantic_errors.py experiments/predictions/api/en_cursive/*__k0.jsonl
    python experiments/semantic_errors.py --multilingual --dictionary fr FILE...

Writes <file>.misnomer.json next to each prediction file, with totals and the
substitutions it labelled SEMANTIC, and prints one line per file.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # churro.py lives in the repo root

app = typer.Typer(add_completion=False)


def _flat(s: str | None) -> str:
    # misnomer aligns words; page answers differ from references mostly in line breaks
    return re.sub(r"\s+", " ", s or "").strip()


def _key(w: str) -> str:
    return re.sub(r"[\W_]", "", w).casefold()


def _clear(word_scores: list) -> list[bool]:
    """Which SEMANTIC labels are clear word-for-word misreadings.

    Drops case or punctuation variants (a.m / AM), single letters, and substitutions
    inside a run of 3 or more: there the alignment has lost track, usually because
    the page was read in a different order, and the word pairs are not misreadings.
    """
    subs = [w.alignment_type == "SUBSTITUTION" for w in word_scores]
    in_run = [False] * len(subs)
    i = 0
    while i < len(subs):
        j = i
        while j < len(subs) and subs[j]:
            j += 1
        if j - i >= 3:
            in_run[i:j] = [True] * (j - i)
        i = max(j, i + 1)
    return [w.error_type == "SEMANTIC" and not in_run[k] and _key(w.predicted_word) != _key(w.ground_truth_word)
            and min(len(_key(w.predicted_word)), len(_key(w.ground_truth_word))) >= 2
            for k, w in enumerate(word_scores)]  # fmt: skip


def _chunks(pred: str, ref: str, size: int = 60) -> list[tuple[str, str]]:
    """Cut a long page into pieces of about `size` reference words, at words both texts share.

    misnomer's memory grows steeply with text length, and whole pages exhaust it. Cutting
    at a word the two texts agree on keeps each piece of the answer with its own stretch
    of the reference.
    """
    from rapidfuzz.distance import Levenshtein

    p, r = pred.split(), ref.split()
    if len(r) <= 2 * size:
        return [(pred, ref)]
    cuts, last = [(0, 0)], 0
    for op in Levenshtein.opcodes(p, r):
        if op.tag != "equal":
            continue
        for k in range(op.src_end - op.src_start):
            pi, ri = op.src_start + k, op.dest_start + k
            if ri - last >= size and len(r) - ri >= size // 2:
                cuts.append((pi, ri))
                last = ri
    cuts.append((len(p), len(r)))
    pieces = []
    for (a, c), (b, d) in zip(cuts, cuts[1:]):
        if d <= c:
            continue
        n = max(1, round(max(b - a, d - c) / (2 * size)))  # no shared word for a long stretch: cut evenly
        for k in range(n):
            pa, pb = a + (b - a) * k // n, a + (b - a) * (k + 1) // n
            ra, rb = c + (d - c) * k // n, c + (d - c) * (k + 1) // n
            pieces.append((" ".join(p[pa:pb]), " ".join(r[ra:rb])))
    return [(x, y) for x, y in pieces if y]


@app.command()
def main(
    files: list[Path] = typer.Argument(..., help="Prediction .jsonl files (predict.py or api_predict.py)"),
    multilingual: bool = typer.Option(False, help="Multilingual embedder, for languages other than English"),
    dictionary: str = typer.Option("en", help="pyspellchecker language for the garble gate (en, fr, ar, ...)"),
    tradition: str = typer.Option(None, help="misnomer spelling profile: early-modern-latin-print, "
                                  "early-modern-german-fraktur, medieval-latin-script (default: modern)"),
    limit: int = typer.Option(0, help="Score only the first N items of each file (0 = all)"),
    same_as: Path = typer.Option(None, help="Score only the items (by index) in this .jsonl, e.g. an API sample"),
    device: str = typer.Option("cuda"),
):
    import misnomer
    from churro import to_text  # CHURRO-3B answers in XML

    cfg = misnomer.ScorerConfig(device=device, use_multilingual_embedder=multilingual, dictionary_lang=dictionary,
                                tradition=tradition)
    scorer = misnomer.Scorer(cfg)  # loads the models once for all files
    for path in files:
        recs = [r for r in map(json.loads, path.open()) if not r.get("error")]
        if same_as:
            keep = {json.loads(line)["index"] for line in same_as.open()}
            recs = [r for r in recs if r["index"] in keep]
        if limit:
            recs = recs[:limit]
        totals = {"items": 0, "ref_words": 0, "semantic": 0, "obvious": 0, "numeric": 0, "normalization": 0,
                  "archaizing": 0, "garble": 0, "segmentation": 0, "refusals": 0, "semantic_clear": 0,
                  "skipped_runaway": 0, "substitutions": 0, "insertions": 0, "deletions": 0,
                  "override": 0, "override_scored": 0, "hallucinated": 0}  # fmt: skip
        examples, subs, t0 = [], [], time.time()
        for r in recs:
            pred, ref = _flat(to_text(r.get("prediction") or "")), _flat(r["reference"])
            if not ref:
                continue
            if len(pred) > 2 * len(ref):  # a repetition loop: nothing to align, and it can exhaust memory
                totals["skipped_runaway"] += 1
                continue
            totals["items"] += 1
            totals["ref_words"] += len(ref.split())
            pieces = _chunks(pred, ref)
            flagged = 0
            for piece_pred, piece_ref in pieces:
                rep = scorer.score(piece_pred, piece_ref)
                flagged += _add(totals, examples, subs, rep, r["index"])
            totals["hallucinated"] += flagged * 2 >= len(pieces)  # most of the page
        _report(path, totals, examples, subs, cfg, multilingual, dictionary, same_as, t0)


def _add(totals: dict, examples: list, subs: list, rep, index) -> bool:
    """Add one misnomer report to the totals; True if misnomer called the text hallucinated."""
    totals["semantic"] += rep.semantic_error_count
    totals["obvious"] += rep.obvious_error_count
    for k in ("numeric", "normalization", "archaizing", "garble", "segmentation"):
        totals[k] += getattr(rep, f"{k}_count", 0) or 0
    totals["refusals"] += bool(rep.is_refusal)
    for w in rep.word_scores:
        kind = w.alignment_type
        if kind == "INSERTION":
            totals["insertions"] += 1
        elif kind == "DELETION":
            totals["deletions"] += 1
        elif kind == "SUBSTITUTION":
            totals["substitutions"] += 1
            subs.append({"index": index, "predicted": w.predicted_word, "reference": w.ground_truth_word,
                         "type": w.error_type, "delta": None if w.delta is None else round(w.delta, 3),
                         "anchor": None if w.anchor_confidence is None else round(w.anchor_confidence, 3),
                         "context_words": w.context_words})  # fmt: skip
            if w.override_risk is not None:  # does the language model prefer the wrong word?
                totals["override_scored"] += 1
                totals["override"] += w.override_risk > 0.5
    clear = _clear(rep.word_scores)
    totals["semantic_clear"] += sum(clear)
    examples += [{"index": index, "predicted": w.predicted_word, "reference": w.ground_truth_word,
                  "score": round(w.composite_score, 3), "clear": c}
                 for w, c in zip(rep.word_scores, clear) if w.error_type == "SEMANTIC"]  # fmt: skip
    return rep.document_error_type == "hallucinated"


def _report(path, totals, examples, subs, cfg, multilingual, dictionary, same_as, t0) -> None:
    """Write <file>.misnomer.json and print one line."""
    keys = ("semantic", "semantic_clear", "obvious", "substitutions", "insertions", "deletions", "normalization", "garble")
    per_k = {k: round(1000 * totals[k] / max(totals["ref_words"], 1), 2) for k in keys}
    out = path.with_suffix(".misnomer.json")
    out.write_text(json.dumps({"file": str(path), "scorer": "misnomer " + cfg.scorer_version,
                               "multilingual": multilingual, "dictionary": dictionary, "tradition": cfg.tradition,
                               "same_as": str(same_as) if same_as else None, **totals,
                               "per_1000_words": per_k, "semantic_substitutions": examples,
                               "substitutions_all": subs},
                              ensure_ascii=False, indent=1))  # fmt: skip
    print(f"{path.parent.name}/{path.stem:40s} items {totals['items']:5d} (runaway {totals['skipped_runaway']})  semantic {totals['semantic']:5d} "
          f"({per_k['semantic']:.1f}/1000 words; clear {totals['semantic_clear']}, {per_k['semantic_clear']:.1f})  obvious {totals['obvious']:5d} ({per_k['obvious']:.1f}/1000)  "
          f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip


if __name__ == "__main__":
    app()
