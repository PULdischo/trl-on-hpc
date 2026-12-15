"""What kinds of errors do models make, before and after fine-tuning?

Reads the <file>.misnomer.json files written by semantic_errors.py and reports, per
dataset and model, the error classes of Haverals & Janco, "Not Flawless, but Good
Enough" (Computational Humanities Research 2027), measured the way that article does:

- invisible substitutions per 1,000 reference words: real words in place of the reference
  word (misnomer's SEMANTIC and OBVIOUS), which no dictionary check catches
- more expected %: the share of those that move toward the word a small language model
  finds more probable in context (delta > 0), counting only pairs the character alignment
  supports (anchor confidence >= 0.25)
- garble, silent normalization, fake authenticity (misnomer's ARCHAIZING) and numbers,
  per 1,000 words
- names: invisible substitutions of a capitalized word that is not the first of its text
- omissions: answers with less than half the reference's words ("short"), and the share
  of reference words missing over all pages. Short pages and runaways (more than twice the
  reference) are left out of the rates above: aligning a few words against a whole page,
  or a loop against it, gives meaningless substitutions.
- answers misnomer judges hallucinated

Pairs that at least half of the models on a dataset share are taken to be errors in the
reference and left out, as in the article (5 of its 10 systems).

    python experiments/error_kinds.py            # our experiments: prints the tables, writes error_kinds.csv
    python experiments/error_kinds.py predictions/before.misnomer.json predictions/after.misnomer.json
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP.parent))
from churro import to_text  # noqa: E402  CHURRO-3B answers in XML
P = EXP / "predictions"

# dataset -> [(label, misnomer file)], in the order to print
DATASETS = {
    "Medieval French lines (CREMMA)": [
        ("untrained", "cremma_lines/n0_s1"), ("+250 lines", "cremma_lines/n250_s1"),
        ("+1,000 lines", "cremma_lines/n1000_s1"), ("+10,000 lines", "cremma_lines/n10000_s1")],
    "French newspaper regions": [
        ("untrained", "pilots/news_regions__n0"), ("PaddleOCR-VL", "pilots/news_regions__paddleocr"),
        ("+500 regions", "pilots/news_regions__n500"), ("+3,000 regions", "pilots/news_regions__n3000")],
    "English cursive pages": [
        ("untrained", "pilots/en_cursive__n0"), ("+100 pages", "pilots/en_cursive__n100"),
        ("+500 pages", "pilots/en_cursive__n500"), ("CHURRO-3B", "pilots/en_cursive__churro3b")],
    "English print pages": [
        ("untrained", "en_print/n0_s1"), ("+50 pages", "en_print/n50_s1"), ("+100 pages", "en_print/n100_s1"),
        ("+250 pages", "en_print/n250_s1"), ("+500 pages", "en_print/n500_s1"), ("+1,000 pages", "en_print/n1000_s1"),
        ("CHURRO-3B", "en_print/churro3b_n0_s1"), ("CHURRO-3B +100", "en_print/churro3b_n100_s1")],
    "Spanish handwriting pages": [
        ("untrained", "es_handwriting_ngram12/n0_s1"), ("+100 pages", "es_handwriting_ngram12/n100_s1"),
        ("+250 pages", "es_handwriting_ngram12/n250_s1"), ("+500 pages", "es_handwriting_ngram12/n500_s1"),
        ("+1,000 pages", "es_handwriting_ngram12/n1000_s1"), ("CHURRO-3B", "es_handwriting_ngram12/churro3b_n0_s1"),
        ("CHURRO-3B +100", "es_handwriting_ngram12/churro3b_n100_s1")],
    "Dutch archive pages": [
        ("untrained", "dutch_archive/qwen3vl8b_n0"), ("+50 pages", "dutch_archive/qwen3vl8b_n50"),
        ("+100 pages", "dutch_archive/qwen3vl8b_n100"), ("+500 pages", "dutch_archive/qwen3vl8b_n500"),
        ("CHURRO-3B", "dutch_archive/churro3b_n0"), ("CHURRO-3B +500", "dutch_archive/churro3b_n500")],
    "Arabic book pages": [
        ("untrained", "pilots/ar_print__n0"), ("+50 pages", "pilots/ar_print__n50"),
        ("+127 pages", "pilots/ar_print__n127"), ("CHURRO-3B", "pilots/ar_print__churro3b"),
        ("PaddleOCR-VL", "pilots/ar_print__paddleocr")],
}  # fmt: skip
API = {"Medieval French lines (CREMMA)": "cremma_lines", "French newspaper regions": "news_regions",
       "English cursive pages": "en_cursive", "English print pages": "en_print",
       "Spanish handwriting pages": "es_handwriting", "Dutch archive pages": "dutch_archive", "Arabic book pages": "ar_print"}  # fmt: skip
FRONTIER = [("Claude Opus 5.5", "claude-opus-5-5"), ("Gemini 3.1 Pro", "gemini-3.1-pro-preview"),
            ("GPT-6.2", "gpt-6.2-sol")]  # fmt: skip
for ds, folder in API.items():
    DATASETS[ds] += [(label, f"api/{folder}/{name}__k0") for label, name in FRONTIER]
# CHURRO-3B against its base model, on the CHURRO-DS test pages (from ../not_flawless)
LANGS = {"en": "English", "fr": "French", "de": "German", "es": "Spanish", "nl": "Dutch", "it": "Italian",
         "pt": "Portuguese"}  # fmt: skip
for code, lang in LANGS.items():
    DATASETS[f"CHURRO-DS {lang} pages"] = [("Qwen2.5-VL-3B (base)", f"churro_vs_base/qwen25vl3b__{code}"),
                                           ("CHURRO-3B (fine-tuned)", f"churro_vs_base/churro3b__{code}")]

INVISIBLE = {"SEMANTIC", "OBVIOUS"}


def _key(s: dict) -> tuple:
    return s["index"], s["reference"].casefold(), s["predicted"].casefold()


def _words(s: str) -> int:
    return len(s.split())


def _pages(d: dict) -> dict:
    """Per scored item: (reference words, answer words, runaway?), as semantic_errors.py chose them."""
    recs = [json.loads(line) for line in open(EXP.parent / d["file"])]
    recs = [r for r in recs if not r.get("error")]
    if d.get("same_as"):
        keep = {json.loads(line)["index"] for line in open(EXP.parent / d["same_as"])}
        recs = [r for r in recs if r["index"] in keep]
    out = {}
    for r in recs:
        pred, ref = " ".join(to_text(r.get("prediction") or "").split()), " ".join(r["reference"].split())
        if ref:
            out[r["index"]] = (_words(ref), _words(pred), len(pred) > 2 * len(ref))
    return out


def analyse(ds: str, arms: list[tuple[str, str]]) -> list[dict]:
    data = []
    for label, stem in arms:
        f = Path(stem) if stem.endswith(".misnomer.json") else P / f"{stem}.misnomer.json"
        if f.exists():
            d = json.loads(f.read_text())
            if "substitutions_all" in d:
                data.append((label, d, _pages(d)))
    if not data:
        return []
    shared = Counter(k for _, d, _ in data for k in {_key(s) for s in d["substitutions_all"]})
    suspect = {k for k, n in shared.items() if len(data) >= 4 and n * 2 >= len(data)}  # reference probably wrong
    rows = []
    for label, d, pages in data:
        short = {i for i, (rw, pw, run) in pages.items() if not run and pw < rw / 2}
        runaway = {i for i, (_, _, run) in pages.items() if run}
        ok = set(pages) - short - runaway
        words = max(sum(pages[i][0] for i in ok), 1)
        ref_all = max(sum(rw for rw, _, _ in pages.values()), 1)
        missing = sum(max(rw - pw, 0) for rw, pw, run in pages.values() if not run)
        subs = [s for s in d["substitutions_all"] if _key(s) not in suspect and s["index"] in ok]
        inv = [s for s in subs if s["type"] in INVISIBLE]
        clean = [s for s in inv if s["delta"] is not None and (s["anchor"] is None or s["anchor"] >= 0.25)]
        names = [s for s in clean if s["reference"][:1].isupper() and (s["context_words"] or 0) > 0]
        per_k = lambda n: round(1000 * n / words, 1)  # noqa: E731
        kinds = Counter(s["type"] for s in subs)
        rows.append({
            "dataset": ds, "model": label, "items": len(pages), "scored": len(ok), "runaways": len(runaway),
            "short": len(short), "words_missing_pct": round(100 * missing / ref_all, 1), "ref_words": words,
            "invisible_per_1000": per_k(len(inv)),
            "more_expected_pct": round(100 * sum(s["delta"] > 0 for s in clean) / len(clean)) if clean else None,
            "clean_pairs": len(clean),
            "names_per_1000": per_k(len(names)),
            "names_more_expected_pct": round(100 * sum(s["delta"] > 0 for s in names) / len(names)) if names else None,
            "garble_per_1000": per_k(kinds["GARBLE"]),
            "normalization_per_1000": per_k(kinds["NORMALIZATION"]),
            "archaizing_per_1000": per_k(kinds["ARCHAIZING"]),
            "numbers_per_1000": per_k(kinds["NUMERIC"]),
            "hallucinated": d["hallucinated"], "reference_suspect_pairs": len(suspect),
        })  # fmt: skip
    return rows


def main() -> None:
    datasets = DATASETS
    if sys.argv[1:]:  # your own files, compared as one dataset
        datasets = {"your files": [(Path(f).name.removesuffix(".misnomer.json"), f) for f in sys.argv[1:]]}
    rows = [r for ds, arms in datasets.items() for r in analyse(ds, arms)]
    cols = ["model", "items", "scored", "runaways", "short", "words_missing_pct", "invisible_per_1000",
            "more_expected_pct", "clean_pairs", "names_per_1000", "garble_per_1000", "normalization_per_1000",
            "archaizing_per_1000", "hallucinated"]  # fmt: skip
    for ds in datasets:
        sel = [r for r in rows if r["dataset"] == ds]
        if not sel:
            continue
        print(f"\n== {ds}  (reference-suspect pairs set aside: {sel[0]['reference_suspect_pairs']})")
        print("  ".join(f"{c[:14]:>14s}" for c in cols))
        for r in sel:
            print("  ".join(f"{str(r[c])[:14]:>14s}" for c in cols))
    if rows and not sys.argv[1:]:
        with open(EXP / "error_kinds.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
