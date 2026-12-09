"""Find training data for a language, period, script or document type.

Searches two open collections of historical transcriptions:

* CHURRO-DS (https://huggingface.co/datasets/stanford-oval/churro-dataset):
  ~100K pages, 155 collections, 46 languages. Research use only.
* HTR-United (https://htr-united.github.io): ~140 ALTO / PAGE XML datasets.

Run it on the login node (it needs internet the first time):

    python find_data.py --language Spanish --from 1500 --to 1700 --type handwriting
    python find_data.py --language fra --language lat --century 15
    python find_data.py --language French --from 1400 --to 1600 --write-config configs/french_1400_1600.yaml

Languages can be English names (French) or ISO 639-3 codes (fra, frm, fro).
Historical varieties are included: French also finds Middle French (frm) and Old French (fro).
Dates for CHURRO are *estimated* from each page's description.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)

HTR_UNITED_CATALOG = "https://raw.githubusercontent.com/HTR-United/htr-united/master/catalog.json"

# CHURRO language name -> ISO 639-3 codes used by HTR-United (modern + historical varieties)
LANGUAGES = {
    "Arabic": ["ara"], "Bangla": ["ben"], "Bulgarian": ["bul"], "Catalan": ["cat"],
    "Chinese": ["zho", "lzh", "chi"], "Corsican": ["cos"], "Croatian": ["hrv"], "Czech": ["ces", "cze"],
    "Danish": ["dan"], "Dutch": ["nld", "dum", "dut"], "English": ["eng", "enm", "ang"],
    "Estonian": ["est"], "Finnish": ["fin"], "French": ["fra", "frm", "fro", "fre"],
    "German": ["deu", "gmh", "goh", "ger"], "Greek": ["ell", "grc", "gre"], "Hebrew": ["heb", "hbo"],
    "Hindi": ["hin"], "Hungarian": ["hun"], "Indonesian": ["ind"], "Italian": ["ita"],
    "Japanese": ["jpn"], "Javanese": ["jav"], "Khmer": ["khm"], "Latin": ["lat"], "Latvian": ["lav"],
    "Malay": ["msa", "zlm"], "Malayalam": ["mal"], "Newari": ["new"], "Norwegian": ["nor", "nob", "nno"], "Icelandic": ["isl", "ice", "non"], "Old Norse": ["non"],
    "Occitan": ["oci", "pro"], "Pali": ["pli"], "Persian": ["fas", "pes", "per"], "Polish": ["pol"],
    "Portuguese": ["por"], "Romanian": ["ron", "rum"], "Russian": ["rus"], "Sanskrit": ["san"],
    "Serbian": ["srp"], "Slavic": ["chu"], "Slovak": ["slk"], "Slovenian": ["slv"],
    "Sorbian": ["hsb", "dsb"], "Spanish": ["spa", "osp"], "Swedish": ["swe"], "Syriac": ["syr"],
    "Turkish": ["tur", "ota"], "Vietnamese": ["vie"], "Yiddish": ["yid"],
}  # fmt: skip
CODE_TO_NAME = {code: name for name, codes in LANGUAGES.items() for code in codes}
# Other codes seen in HTR-United, shown by name (not grouped with a modern language)
OTHER_CODES = {"arg": "Aragonese", "vec": "Venetian", "bra": "Braj", "bar": "Bavarian", "mga": "Middle Irish",
               "sga": "Old Irish", "gle": "Irish", "cym": "Welsh", "eus": "Basque", "glg": "Galician",
               "lad": "Ladino", "ota": "Ottoman Turkish", "cop": "Coptic", "gez": "Ge'ez", "arc": "Aramaic",
               "chu": "Church Slavonic", "lit": "Lithuanian", "ukr": "Ukrainian", "kor": "Korean"}  # fmt: skip


def resolve_languages(values: list[str]) -> tuple[set[str], set[str]]:
    """User input (names or codes) -> (CHURRO names, ISO 639-3 codes)."""
    names, codes = set(), set()
    for v in values:
        name = next((n for n in LANGUAGES if n.lower() == v.lower()), None) or CODE_TO_NAME.get(v.lower())
        if name:
            names.add(name)
            codes.update(LANGUAGES[name])
        else:  # unknown: try it as-is in both catalogs
            names.add(v)
            codes.add(v.lower())
    return names, codes


def _as_list(x):
    return x if isinstance(x, list) else [x] if x else []


def _overlaps(lo, hi, start, end) -> bool:
    return (start is None or hi is None or hi >= start) and (end is None or lo is None or lo <= end)


# --------------------------------------------------------------------------- #
# CHURRO
# --------------------------------------------------------------------------- #
def search_churro(names, start, end, doc_type, script, text, include_undated, secondary=False):
    from churro import load_index

    idx = load_index()
    if names:
        keep = idx["main_language"].isin(names)
        if secondary:  # also pages where the language appears, but isn't the main one
            langs = idx["languages"].map(lambda s: set(json.loads(s)) if s.startswith("[") else {s})
            keep |= langs.map(lambda s: bool(s & names))
        idx = idx[keep]
    if doc_type:
        idx = idx[idx["document_type"] == doc_type]
    if script:
        idx = idx[idx["main_script"].str.contains(script, case=False, regex=False)]
    if text:
        idx = idx[idx["description"].str.contains(text, case=False, regex=False)
                  | idx["dataset_id"].str.contains(text, case=False, regex=False)]

    groups = []
    for (ds, lang, dtype), g in idx.groupby(["dataset_id", "main_language", "document_type"]):
        years = g["year"].dropna()
        lo = int(years.quantile(0.1)) if len(years) else None
        hi = int(years.quantile(0.9)) if len(years) else None
        if (start or end) and lo is None and not include_undated:
            continue
        if not _overlaps(lo, hi, start, end):
            continue
        groups.append({
            "dataset_id": ds, "language": lang, "type": dtype, "script": g["main_script"].mode().iat[0],
            "train": int((g["split"] == "train").sum()), "dev": int((g["split"] == "dev").sum()),
            "test": int((g["split"] == "test").sum()), "years": (lo, hi), "dated": round(len(years) / len(g), 2),
            "date_confidence": "low" if len(years) < max(5, 0.1 * len(g)) else "ok",
            "example": g["description"].dropna().iloc[0] if g["description"].notna().any() else "",
            "rows": g,
        })  # fmt: skip
    return sorted(groups, key=lambda x: -x["train"])


def print_churro(groups):
    print("\n=== CHURRO-DS (stanford-oval/churro-dataset; research use only) ===")
    if not groups:
        print("No matching collections.")
        return
    print(f"{'collection':22} {'language':11} {'type':11} {'years (est.)':13} {'train':>6} {'dev':>4} {'test':>4}")
    for g in groups:
        lo, hi = g["years"]
        yrs = (f"{lo}-{hi}" + ("?" if g["date_confidence"] == "low" else "")) if lo else "unknown"
        print(f"{g['dataset_id'][:22]:22} {g['language'][:11]:11} {g['type']:11} {yrs:13} "
              f"{g['train']:6d} {g['dev']:4d} {g['test']:4d}   {g['example'][:70]}")
    rows = __import__("pandas").concat([g["rows"] for g in groups])
    files = rows.drop_duplicates("file")
    if any(g["date_confidence"] == "low" for g in groups):
        print("? = dated from only a few pages' descriptions; treat with care.")
    print(f"\nTotal: {sum(g['train'] for g in groups)} training pages in {len(groups)} collection(s). "
          f"They are in {len(files)} of 107 data files ({files['file_bytes'].sum() / 1e9:.1f} GB to download "
          "instead of 139 GB).")


# --------------------------------------------------------------------------- #
# HTR-United
# --------------------------------------------------------------------------- #
def search_htr_united(codes, start, end, doc_type, script, text, include_undated):
    req = urllib.request.Request(HTR_UNITED_CATALOG, headers={"User-Agent": "trl-on-hpc"})
    with urllib.request.urlopen(req, timeout=60) as r:
        catalog = json.load(r)
    hits = []
    for e in catalog.values():
        langs = [str(x).lower() for x in _as_list(e.get("language"))]
        if codes and not set(langs) & codes:
            continue
        stype = str(e.get("script-type", ""))
        kind = "handwriting" if "manuscript" in stype else "print" if "typed" in stype else "?"
        if doc_type and kind != doc_type and not stype.startswith("mainly"):
            continue
        scripts = [s.get("iso", "") if isinstance(s, dict) else str(s) for s in _as_list(e.get("script"))]
        if script and not any(script.lower() in s.lower() for s in scripts):
            continue
        blob = " ".join(str(e.get(k, "")) for k in ("title", "description", "project-name")).lower()
        if text and text.lower() not in blob:
            continue
        t = e.get("time") or {}
        lo = int(t["notBefore"]) if str(t.get("notBefore", "")).lstrip("-").isdigit() else None
        hi = int(t["notAfter"]) if str(t.get("notAfter", "")).lstrip("-").isdigit() else None
        if (start or end) and lo is None and hi is None and not include_undated:
            continue
        if not _overlaps(lo, hi, start, end):
            continue
        volume = {v.get("metric"): v.get("count") for v in _as_list(e.get("volume")) if isinstance(v, dict)}
        url = str(e.get("url", ""))
        if "zenodo" in url:
            how = f"python fetch.py zenodo {url} data/<name>"
        elif "github.com" in url or "gitlab" in url:
            how = f"git clone --depth 1 {url} data/<name>"
        else:
            how = f"download from {url}"
        licenses = ", ".join(lic.get("name", "") for lic in _as_list(e.get("license")) if isinstance(lic, dict))
        hits.append({"title": e.get("title", ""), "languages": langs, "years": (lo, hi), "type": stype,
                     "format": e.get("format"), "lines": volume.get("lines"), "pages": volume.get("pages")
                     or volume.get("images") or volume.get("files"), "license": licenses, "how": how})
    return sorted(hits, key=lambda h: -int(h["lines"] or 0))


def print_htr_united(hits):
    print("\n=== HTR-United (ALTO / PAGE XML) ===")
    if not hits:
        print("No matching datasets.")
        return
    for h in hits:
        lo, hi = h["years"]
        print(f"\n{h['title']}")
        print(f"  {', '.join(h['languages'])} | {lo}-{hi} | {h['type']} | {h['format']} | "
              f"{h['lines'] or '?'} lines, {h['pages'] or '?'} pages | license: {h['license'] or '?'}")
        print(f"  {h['how']}")
    print(f"\nTotal: {len(hits)} dataset(s), {sum(int(h['lines'] or 0) for h in hits)} lines.")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def write_config(path: Path, groups, hits, model: str, description: str):
    import pandas as pd
    import yaml

    rows = pd.concat([g["rows"] for g in groups]) if groups else None
    lines = [
        f"# Generated by: python find_data.py {description}",
        "# Download (login node):  python fetch.py config " + str(path),
        "# Then:                   sbatch train.slurm " + str(path),
        "",
    ]
    sources = []
    if rows is not None:
        files = {s: sorted(rows[rows["split"] == s]["file"].unique()) for s in ("train", "dev", "test")}
        churro = {
            "source": "hub", "name": "stanford-oval/churro-dataset",
            "data_files": {s: f for s, f in files.items() if f},
            "train_split": "train", "eval_split": "dev" if files["dev"] else None,
            "test_split": "test" if files["test"] else None,
            "response_column": "cleaned_transcription",
            "filters": [{"dataset_id": g["dataset_id"], "main_language": g["language"], "document_type": g["type"]}
                        for g in groups],  # one per matching collection
        }  # fmt: skip
        sources.append({k: v for k, v in churro.items() if v is not None})
    cfg = {
        "model": {"name": model, "quantization": "none"},
        "data": {
            "sources": sources,
            "prompt": "Transcribe all the text on this page, line by line. Keep the original spelling and abbreviations.",
            "churro_output": "text",
            "max_image_size": 1536,
            "max_eval_samples": 100,
        },
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05,
                 "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        "training": {"output_dir": f"outputs/{path.stem}", "num_train_epochs": 1,
                     "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
                     "gradient_accumulation_steps": 16, "learning_rate": 5.0e-5, "lr_scheduler_type": "cosine",
                     "warmup_steps": 0.03, "logging_steps": 10, "eval_strategy": "steps", "eval_steps": 200,
                     "save_strategy": "steps", "save_steps": 200, "save_total_limit": 2,
                     "dataloader_num_workers": 4},
        "predict": {"max_new_tokens": 2048},
    }  # fmt: skip
    body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=120)
    if hits:  # HTR-United data must be downloaded first, so add them as ready-to-uncomment sources
        extra = ["", "# HTR-United datasets that match. Download one, then move its block into data.sources:"]
        for h in hits:
            extra += [f"#  # {h['title']} ({h['license'] or 'check license'})", f"#  # {h['how']}",
                      "#  - source: xml", "#    path: data/<name>", "#    unit: page", "#"]
        body += "\n".join(extra) + "\n"
    if rows is None:
        body = body.replace("  sources: []\n", "  sources:   # add the HTR-United datasets below\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + body)
    print(f"\nWrote {path}")


# --------------------------------------------------------------------------- #
# Overview: which languages have how much data
# --------------------------------------------------------------------------- #
LINES_PER_PAGE = 30  # rough, to compare HTR-United line counts with CHURRO page counts


def _tier(pages: float) -> str:
    # From the learning curves (README, "Usage: how much data and time"): on print, ~250 pages
    # gave most of the gain; handwriting was still improving at 1,000 pages; 50 pages helped a little.
    return "plenty" if pages >= 1000 else "good" if pages >= 250 else "some" if pages >= 50 else "little"


def overview(doc_type: str | None, as_markdown: bool):
    """One row per language: CHURRO pages + HTR-United pages/lines, by type, with periods."""
    from collections import defaultdict

    from churro import load_index

    idx = load_index()
    idx = idx[idx["split"] == "train"]
    table = defaultdict(lambda: {"churro_hand": 0, "churro_print": 0, "htr_hand_pages": 0.0, "htr_print_pages": 0.0,
                                 "htr_lines": 0, "htr_sets": 0, "churro_sets": set(), "years": []})  # fmt: skip
    for (lang, dtype, ds), g in idx.groupby(["main_language", "document_type"] + ["dataset_id"]):
        row = table[lang]
        row["churro_hand" if dtype == "handwriting" else "churro_print"] += len(g)
        row["churro_sets"].add(ds)
        if g["year"].notna().sum() >= 5:
            row["years"].append(int(g["year"].median()))

    req = urllib.request.Request(HTR_UNITED_CATALOG, headers={"User-Agent": "trl-on-hpc"})
    with urllib.request.urlopen(req, timeout=60) as r:
        catalog = json.load(r)
    for e in catalog.values():
        volume = {v.get("metric"): int(v.get("count") or 0) for v in _as_list(e.get("volume")) if isinstance(v, dict)}
        lines = volume.get("lines", 0)
        pages = volume.get("pages") or volume.get("images") or (lines / LINES_PER_PAGE if lines else volume.get("files", 0))
        hand = "manuscript" in str(e.get("script-type", ""))
        langs = sorted({CODE_TO_NAME.get(str(c).lower()) or OTHER_CODES.get(str(c).lower(), str(c))
                        for c in _as_list(e.get("language"))})
        t = e.get("time") or {}
        for lang in langs:  # a multilingual dataset counts (split evenly) for each of its languages
            row = table[lang]
            row["htr_hand_pages" if hand else "htr_print_pages"] += pages / len(langs)
            row["htr_lines"] += lines // len(langs)
            row["htr_sets"] += 1
            for k in ("notBefore", "notAfter"):
                if str(t.get(k, "")).lstrip("-").isdigit():
                    row["years"].append(int(t[k]))

    rows = []
    for lang, r in table.items():
        hand = r["churro_hand"] + r["htr_hand_pages"]
        prnt = r["churro_print"] + r["htr_print_pages"]
        if doc_type == "handwriting":
            total = hand
        elif doc_type == "print":
            total = prnt
        else:
            total = hand + prnt
        if total < 1:
            continue
        centuries = sorted({(y - 1) // 100 + 1 for y in r["years"] if y > 0})
        period = f"{_ordinal(centuries[0])}-{_ordinal(centuries[-1])} c." if centuries else "?"
        rows.append((lang, round(hand), round(prnt), r["htr_lines"], len(r["churro_sets"]), r["htr_sets"], period,
                     _tier(total), total))  # fmt: skip
    rows.sort(key=lambda x: -x[-1])
    rows = [r[:-1] for r in rows]

    head = ("language", "handwriting pages", "print pages", "HTR-United lines", "CHURRO collections",
            "HTR-United datasets", "period", "amount")  # fmt: skip
    if as_markdown:
        print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        for r in rows:
            print("| " + " | ".join(str(x) for x in r) + " |")
    else:
        print(f"{head[0]:14} {'hand pp':>8} {'print pp':>9} {'HTR lines':>10} {'CHURRO':>7} {'HTR-U':>6}  {'period':16} amount")
        for r in rows:
            print(f"{r[0][:14]:14} {r[1]:8d} {r[2]:9d} {r[3]:10d} {r[4]:7d} {r[5]:6d}  {r[6]:16} {r[7]}")
    print(f"\nPages = CHURRO training pages + HTR-United pages (or lines / {LINES_PER_PAGE} when only lines are "
          "given). Historical varieties count under the modern language (Old French -> French). "
          "Periods are approximate. CHURRO-DS is for research use only.")


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


@app.command()
def main(
    language: list[str] = typer.Option(None, "--language", "-l", help="Name or ISO 639-3 code; repeat for several"),
    start: int = typer.Option(None, "--from", help="Earliest year"),
    end: int = typer.Option(None, "--to", help="Latest year"),
    century: int = typer.Option(None, help="e.g. 15 for 1401-1500 (instead of --from/--to)"),
    doc_type: str = typer.Option(None, "--type", help="handwriting or print"),
    script: str = typer.Option(None, help="e.g. Latin, Hebrew, Arabic, Fraktur, Latn"),
    search: str = typer.Option(None, help="Words to look for in titles and descriptions"),
    source: str = typer.Option("both", help="churro, htr-united or both"),
    include_undated: bool = typer.Option(False, help="Also show data with no date when filtering by period"),
    write_config_to: Path = typer.Option(None, "--write-config", help="Write a training config for the matches"),
    model: str = typer.Option("Qwen/Qwen2.5-VL-3B-Instruct", help="Base model for --write-config"),
    as_json: bool = typer.Option(False, "--json", help="Print the matches as JSON (for scripts and agents)"),
    secondary: bool = typer.Option(False, help="CHURRO: also match pages where the language is not the main one"),
    show_overview: bool = typer.Option(False, "--overview", help="Table of how much data each language has"),
    markdown: bool = typer.Option(False, help="With --overview: print a Markdown table"),
):
    if show_overview:
        return overview(doc_type, markdown)
    if century:
        start, end = (century - 1) * 100 + 1, century * 100
    names, codes = resolve_languages(language or [])
    if doc_type and doc_type not in ("handwriting", "print"):
        raise typer.BadParameter("--type must be handwriting or print")

    groups = search_churro(names, start, end, doc_type, script, search, include_undated, secondary) if source in ("both", "churro") else []
    hits = search_htr_united(codes, start, end, doc_type, script, search, include_undated) if source in ("both", "htr-united") else []

    if as_json:
        out = {"churro": [{k: v for k, v in g.items() if k != "rows"} for g in groups], "htr_united": hits}
        print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
    else:
        print(f"Looking for: languages={sorted(names) or 'any'} ({', '.join(sorted(codes)) or '-'}), "
              f"years={start or '…'}-{end or '…'}, type={doc_type or 'any'}, script={script or 'any'}")
        if source in ("both", "churro"):
            print_churro(groups)
        if source in ("both", "htr-united"):
            print_htr_united(hits)
    if write_config_to:
        args = " ".join(re.sub(r"\s+", " ", a) for a in __import__("sys").argv[1:])
        write_config(write_config_to, groups, hits, model, args)


if __name__ == "__main__":
    app()
