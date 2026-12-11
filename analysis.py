"""Where do transcription errors fall? Character-class error rates and "normalisation".

    python analysis.py predictions/my_run.jsonl [more.jsonl ...]

For each predictions file (from predict.py or api_predict.py) this aligns every prediction with
its reference and reports, per class of reference character, the share that was not reproduced
exactly:
- base:     plain Latin letters a-z, A-Z
- accented: precomposed letters with diacritics (á, é, ø, ǫ, ...)
- nordic:   þ ð æ œ and their capitals (letters a model knows from modern Icelandic/Danish)
- special:  other non-ASCII letters and symbols: MUFI forms (ꝼ ꝛ ⁊ ʀ ɴ ...), private-use characters
- marks:    combining marks (macron/abbreviation strokes, superscript letters such as ͥ ͬ)
- digits, punct, space

and `normalised`: of the reference characters in the special/marks classes that were changed,
the share replaced by (or dropped in favour of) their plain equivalent, e.g. ꝼ -> f, ꝛ -> r,
a combining macron dropped. A high value means the model "modernises" a diplomatic transcription.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

NORDIC = set("þðæœÞÐÆŒ")
# plain equivalents of common MUFI / medieval forms
PLAIN = {"ꝼ": "f", "ꝛ": "r", "ʀ": "r", "ɴ": "n", "ſ": "s", "ƿ": "v", "ꜷ": "au", "⁊": "&", "ẏ": "y",
         "ɢ": "g", "ꝥ": "þ", "ꝩ": "v", "ꝫ": "e", "ꝓ": "p", "ꝑ": "p", "ꝙ": "q", "ꝗ": "q", "ꝯ": "c"}  # fmt: skip


def char_class(ch: str) -> str:
    if ch.isspace():
        return "space"
    if ch.isdigit():
        return "digits"
    cat = unicodedata.category(ch)
    if cat.startswith("M"):
        return "marks"
    if ch.isascii():
        return "base" if ch.isalpha() else "punct"
    if ch in NORDIC:
        return "nordic"
    if ch.isalpha() and unicodedata.decomposition(ch) and not cat == "Co":
        return "accented"
    if cat.startswith("P"):
        return "punct"
    return "special"  # MUFI letters, private-use (Co), symbols


def plain(ch: str) -> str:
    if ch in PLAIN:
        return PLAIN[ch]
    base = unicodedata.normalize("NFKD", ch)
    return "".join(c for c in base if not unicodedata.category(c).startswith("M"))


def _alignment(pred: str, ref: str):
    """(op, ref_index, pred_index) for every reference character: equal/replace/delete."""
    from rapidfuzz.distance import Levenshtein

    ops = {}
    for op in Levenshtein.editops(pred, ref):
        # editops turn pred into ref; from the reference's point of view an "insert" is a missed char
        if op.tag == "replace":
            ops[op.dest_pos] = ("replace", op.src_pos)
        elif op.tag == "insert":
            ops[op.dest_pos] = ("delete", None)
    return ops


def char_class_report(records: list[dict]) -> dict:
    total, wrong = Counter(), Counter()
    changed_special = normalised = 0
    for r in records:
        pred, ref = r.get("prediction") or "", r.get("reference") or ""
        if not ref:
            continue
        ops = _alignment(pred, ref)
        for i, ch in enumerate(ref):
            cls = char_class(ch)
            total[cls] += 1
            if i in ops:
                wrong[cls] += 1
                if cls in ("special", "marks"):
                    changed_special += 1
                    op, j = ops[i]
                    if cls == "marks" and op == "delete":  # abbreviation mark dropped
                        normalised += 1
                    elif op == "replace" and j is not None and pred[j] == plain(ch)[:1]:
                        normalised += 1
    out = {f"err_{c}": wrong[c] / total[c] for c in sorted(total)}
    out |= {f"n_{c}": total[c] for c in sorted(total)}
    out["normalised"] = normalised / changed_special if changed_special else float("nan")
    return out


def bag_of_words_errors(pred: str, ref: str) -> tuple[int, int]:
    """(word errors, reference words), ignoring word order and line breaks.

    Page CER charges a model for reading regions in a different order from the ground truth
    (a stamp or marginal note first, a header last) even when every word is read right.
    Here each word missing from the prediction and each extra word counts as one error,
    as in the bag-of-words measures of OCR evaluation tools. Divide the summed errors by
    the summed reference words for a rate (it can exceed 1, like WER).
    """
    tokens = lambda t: Counter(re.findall(r"\w+", t))  # noqa: E731
    p, r = tokens(pred), tokens(ref)
    return sum(((r - p) + (p - r)).values()), sum(r.values())


def test_sources(config: Path | str) -> list[str]:
    """Source file of every test example, in the order predict.py scores them."""
    from common import go_offline, load_config
    from data import load_splits

    go_offline()
    cfg = load_config(config)
    test = load_splits(cfg["data"])[cfg["data"].get("test_split", "test")]
    return [row.get("source") or "" for row in test]


def _records(path: Path) -> list[dict]:
    latest = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["index"]] = r
    return [latest[i] for i in sorted(latest)]


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        rep = char_class_report(_records(Path(arg)))
        classes = sorted(k[4:] for k in rep if k.startswith("err_"))
        print(arg)
        for c in classes:
            print(f"  {c:9s} {rep['err_' + c]:.3f}  (n={rep['n_' + c]})")
        print(f"  normalised {rep['normalised']:.2f} of changed special characters / marks")
