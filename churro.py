"""Helpers for CHURRO-DS (https://huggingface.co/datasets/stanford-oval/churro-dataset).

CHURRO-DS has ~100K historical document pages from 155 collections, in 46 language
clusters, from 22 centuries. License: research use only.

Its ``cleaned_transcription`` column is XML in CHURRO's own ``<HistoricalDocument>``
format (metadata, then pages with headers, paragraphs, marginal notes, lines).
``to_text`` turns that into plain text, so a model can learn plain transcription.
Keep the XML instead (``churro_output: xml``) to train a model that writes CHURRO's
format, e.g. to keep fine-tuning stanford-oval/churro-3B.

``build_index`` reads only the small metadata columns of every data file (no images)
and saves one row per page: split, file, collection, language, script, print or
handwriting, and a year estimated from the page's description. ``find_data.py`` uses
it to find relevant pages and the few files you need to download.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = "stanford-oval/churro-dataset"
INDEX_PATH = Path(__file__).parent / "data" / "catalogs" / "churro_index.parquet"
SKIP_TAGS = {"Description", "Deletion", "Illegible", "Gap"}  # as in CHURRO's own scoring


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _repair(xml: str) -> str:
    """Make model XML well-formed: drop a half-written tag at the end, drop closing tags that
    close nothing, close tags left open (in order). Text is kept as written."""
    xml = re.sub(r"<[^>]*$", "", xml)
    out, stack, pos = [], [], 0
    for m in re.finditer(r"<(/?)([A-Za-z_][\w.:-]*)\b[^>]*?(/?)>", xml):
        out.append(xml[pos:m.start()])
        pos = m.end()
        close, name, self_closing = m.groups()
        if self_closing:
            out.append(m.group(0))
        elif not close:
            stack.append(name)
            out.append(m.group(0))
        elif name in stack:
            while stack[-1] != name:
                out.append(f"</{stack.pop()}>")
            stack.pop()
            out.append(m.group(0))
    out.append(xml[pos:])
    return "".join(out) + "".join(f"</{n}>" for n in reversed(stack))


def _salvage(xml: str) -> str:
    """Best effort for XML that doesn't parse: the text of each <Line>, skipping the
    elements to_text drops. A model answer cut off mid-page still gets credit for what it wrote."""
    skip = "|".join(SKIP_TAGS)
    xml = re.sub(rf"<({skip})\b[^>]*>.*?</\1>", "", xml, flags=re.S)  # dropped elements
    xml = re.sub(rf"<({skip})\b[^>]*/>", "", xml)
    body = re.split(r"</?Metadata\b[^>]*>", xml)[-1]  # skip metadata if present
    lines = re.findall(r"<Line\b[^>]*>(.*?)(?:</Line>|(?=<Line\b)|$)", body, flags=re.S)
    return "\n".join(t for t in (re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", x)).strip() for x in lines) if t)


def to_text(xml: str) -> str:
    """CHURRO ``<HistoricalDocument>`` XML -> plain text, one line per <Line>.

    Like CHURRO's evaluation code, it keeps the Header, Body and Footer of each page,
    and drops metadata, descriptions, deletions and illegible/gap markers. Blocks
    (paragraphs, marginal notes, ...) are separated by blank lines, pages by two.
    """
    if "HistoricalDocument" not in xml[:500]:
        return xml
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:  # unfinished (cut off at max_new_tokens) or malformed XML
        try:
            root = ET.fromstring(_repair(xml))
        except ET.ParseError:
            return _salvage(xml)

    def inner(el) -> str:  # all text inside el (not its tail), minus skipped elements
        s = el.text or ""
        for c in el:
            if _local(c.tag) not in SKIP_TAGS:
                s += inner(c)
            s += c.tail or ""
        return s

    def blocks(el) -> list[str]:
        out, lines = [], []
        for child in el:
            name = _local(child.tag)
            if name in SKIP_TAGS:
                continue
            if name == "Line":
                lines.append(re.sub(r"\s+", " ", inner(child)).strip())
            elif any(_local(d.tag) == "Line" for d in child.iter()):
                if lines:
                    out.append("\n".join(lines))
                    lines = []
                out += blocks(child)
            else:  # a leaf with text, e.g. <PageNumber>
                t = re.sub(r"\s+", " ", inner(child)).strip()
                if t:
                    lines.append(t)
        if lines:
            out.append("\n".join(lines))
        return [b for b in out if b.strip()]

    pages = []
    for page in (e for e in root.iter() if _local(e.tag) == "Page"):
        parts = []
        for section in page:
            if _local(section.tag) in ("Header", "Body", "Footer"):
                parts += blocks(section)
        if parts:
            pages.append("\n\n".join(parts))
    return "\n\n\n".join(pages).strip()


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #
_YEAR = re.compile(r"(?<![\d.,/-])(1[0-9]{3}|20[0-2][0-9])(?![\d])")
_CENTURY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)[\s-]+(?:or \d{1,2}(?:st|nd|rd|th)[\s-]+)?century\b", re.I)
_ORDINAL_CENTURY = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
    "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(), 1)}  # fmt: skip


def estimate_year(description: str) -> int | None:
    """Rough year from a free-text description ('dated 1814', '18th century', ...)."""
    years = [int(y) for y in _YEAR.findall(description)]
    if years:
        return sorted(years)[len(years) // 2]
    m = _CENTURY.search(description)
    if m:
        return (int(m.group(1)) - 1) * 100 + 50
    m = re.search(r"\b(" + "|".join(_ORDINAL_CENTURY) + r")[\s-]+century\b", description, re.I)
    if m:
        return (_ORDINAL_CENTURY[m.group(1).lower()] - 1) * 100 + 50
    return None


def _description(xml: str) -> str:
    """The free-text <Description> and <PhysicalDescription> of a page."""
    head = xml[:5000]
    parts = re.findall(r"<(?:Physical)?Description>(.*?)</(?:Physical)?Description>", head, re.S)
    return " ".join(p.strip() for p in reversed(parts))  # Description first


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #
META_COLUMNS = ["example_id", "dataset_id", "main_language", "languages", "main_script", "document_type"]


def build_index(path: Path = INDEX_PATH, workers: int = 8):
    """Read the metadata of every CHURRO data file from the Hub (not the images)."""
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from tqdm import tqdm

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{REPO}/data/*.parquet"))
    sizes = {f: fs.info(f)["size"] for f in files}

    def read(f):
        t = pq.ParquetFile(fs.open(f)).read(columns=META_COLUMNS + ["cleaned_transcription"]).to_pandas()
        desc = t.pop("cleaned_transcription").map(_description)
        t["year"] = desc.map(estimate_year).astype("Int64")
        t["description"] = desc.str.replace(r"\s+", " ", regex=True).str.strip().str[:300]
        name = f.split("/")[-1]
        t["file"] = f"data/{name}"
        t["split"] = name.split("-")[0]
        t["file_bytes"] = sizes[f]
        return t

    with ThreadPoolExecutor(workers) as ex:
        parts = list(tqdm(ex.map(read, files), total=len(files), desc="Indexing CHURRO files"))
    index = pd.concat(parts, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    index.to_parquet(path)
    return index


def load_index(path: Path = INDEX_PATH):
    import pandas as pd

    if not path.exists():
        print(f"Building the CHURRO index at {path} (once; about 2 minutes, needs internet)...")
        return build_index(path)
    return pd.read_parquet(path)
