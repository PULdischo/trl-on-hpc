"""Effect of predict.retry_loops, computed from runs already made (no GPU needed).

Decoding is greedy, so "generate normally, and again with no_repeat_ngram_size=12 only when the
answer ended in a loop" gives, for each page, the plain answer, or the guarded run's answer for
pages that looped. Writes experiments/retry_effect.csv.
"""

import csv
import json
from pathlib import Path

EXP = Path(__file__).resolve().parent
rows = []
for guard in sorted((EXP / "predictions" / "es_handwriting_ngram12").glob("*.jsonl")):
    if guard.name.endswith(".verify.jsonl") or not guard.with_suffix(".summary.json").exists():
        continue  # not a predictions file, or that run hasn't finished
    plain = {r["index"]: r for r in map(json.loads, (EXP / "predictions" / "es_handwriting" / guard.name).open())}
    guarded = {r["index"]: r for r in map(json.loads, guard.open())}
    out = {"run": guard.stem}
    for name, recs in (("plain", list(plain.values())), ("guard_always", list(guarded.values())),
                       ("retry_loops", [guarded[i] if plain[i]["loop"] else plain[i] for i in plain])):  # fmt: skip
        chars = [max(len(r["reference"]), 1) for r in recs]
        out[f"{name}_cer"] = round(sum(r["cer"] * n for r, n in zip(recs, chars)) / sum(chars), 3)
        out[f"{name}_median"] = round(sorted(r["cer"] for r in recs)[len(recs) // 2], 3)
        out[f"{name}_nls"] = round(sum(r["nls"] for r in recs) / len(recs), 3)
        out[f"{name}_loops"] = sum(bool(r.get("loop")) for r in recs)
    rows.append(out)
with (EXP / "retry_effect.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['run']:18}", " | ".join(f"{k}: CER {r[k+'_cer']:.3f} med {r[k+'_median']:.3f} NLS {r[k+'_nls']:.3f} "
                                       f"loops {r[k+'_loops']}" for k in ("plain", "guard_always", "retry_loops")))
