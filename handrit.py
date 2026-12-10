"""Fetch page images from handrit.is and pair them with existing PAGE/ALTO ground truth.

handrit.is publishes no reuse licence for its images. Check the terms for your use
(or ask handrit@handrit.is) before downloading. Images stay local: do not redistribute.

The image list comes from the manuscript's TEI record on GitHub (Handrit/Manuscripts),
not from the handrit.is website, which refuses automated clients.

    # list a manuscript's images
    python handrit.py images "AM 519 a 4to"
    # download them, named as the ground truth expects (AlexS-012.jpg for image 12)
    python handrit.py fetch "AM 519 a 4to" data/oicen/gt/AlexS --name "AlexS-{n:03d}.jpg"
    # check that every XML page has an image of the size its coordinates assume
    python handrit.py check data/oicen/gt/AlexS
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help=__doc__)
API = "https://api.github.com/repos/Handrit/Manuscripts"
RAW = "https://raw.githubusercontent.com/Handrit/Manuscripts/master/"
UA = {"User-Agent": "trl-on-hpc (research; HTR ground-truth alignment)"}
CACHE = Path(__file__).parent / "data" / "catalogs" / "handrit_tree.json"
TEI = "{http://www.tei-c.org/ns/1.0}"
XML_BASE = "{http://www.w3.org/XML/1998/namespace}base"


def _get(url: str, timeout: int = 120) -> tuple[bytes, str]:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read(), r.headers.get("Content-Type", "")


def _tree() -> list[str]:
    """Paths of all TEI records in the GitHub repository (cached: about 20,000 entries)."""
    if not CACHE.exists() or time.time() - CACHE.stat().st_mtime > 7 * 86400:
        data = json.loads(_get(f"{API}/git/trees/master?recursive=1")[0])
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps([e["path"] for e in data["tree"] if e["path"].endswith(".xml")]))
    return json.loads(CACHE.read_text())


def _record_id(shelfmark: str) -> str:
    """'AM 519 a 4to' -> 'AM04-0519-a', 'AM 132 fol.' -> 'AM02-0132', 'ÍB 7 a fol.' -> 'IB02-0007-a'."""
    s = shelfmark.strip().replace("Í", "I").replace(".", "")
    m = re.fullmatch(r"(\w+?)\s+(\d+)\s*([a-z]?)\s*(fol|4to|8vo|12mo)", s, re.I)
    if not m:
        return s  # assume it is already an id such as AM04-0519-a
    coll, num, letter, fmt = m.groups()
    fmt_code = {"fol": "02", "4to": "04", "8vo": "08", "12mo": "12"}[fmt.lower()]
    return f"{coll.upper()}{fmt_code}-{int(num):04d}" + (f"-{letter}" if letter else "")


def surfaces(shelfmark: str) -> list[dict]:
    """Images of one manuscript, in handrit order: n, folio id, image URL, width, height."""
    rid = _record_id(shelfmark)
    paths = [p for p in _tree() if Path(p).stem.startswith(rid + "-")
             and re.fullmatch(re.escape(rid) + r"-(is|en|da)", Path(p).stem)]  # fmt: skip
    if not paths:
        raise typer.BadParameter(f"no TEI record for {shelfmark!r} (looked for {rid}-is/en/da.xml)")
    root = ET.fromstring(_get(RAW + urllib.parse.quote(sorted(paths)[0]))[0])
    fac = root.find(f"{TEI}facsimile")
    if fac is None:
        raise typer.BadParameter(f"{shelfmark!r} has no images listed in its record")
    base = fac.get(XML_BASE, "")
    out = []
    for s in fac.findall(f"{TEI}surface"):
        for g in s.findall(f"{TEI}graphic"):
            if g.get("url", "").endswith("SECONDARY_DISPLAY"):
                px = lambda v: int(re.sub(r"\D", "", v or "0") or 0)  # noqa: E731
                out.append({"n": int(s.get("n")), "id": s.get("{http://www.w3.org/XML/1998/namespace}id"),
                            "url": base + g.get("url"), "width": px(g.get("width")), "height": px(g.get("height"))})  # fmt: skip
    return out


@app.command()
def images(shelfmark: str):
    """List a manuscript's images (number, folio id, size)."""
    for s in surfaces(shelfmark):
        print(f"{s['n']:4d}  {s['id']:28s} {s['width']}x{s['height']}")


@app.command()
def fetch(
    shelfmark: str,
    out: Path,
    name: str = typer.Option("{n:04d}.jpg", help="file name; {n} is the handrit image number, {id} the folio id"),
    delay: float = typer.Option(1.0, help="seconds between downloads, to be gentle with the server"),
    only: str = typer.Option("", help="comma-separated image numbers or ranges, e.g. 10-20,33"),
):
    """Download a manuscript's page images (skips files already present)."""
    want = set()
    for part in filter(None, only.split(",")):
        a, _, b = part.partition("-")
        want.update(range(int(a), int(b or a) + 1))
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in surfaces(shelfmark) if not want or s["n"] in want]
    got = 0
    for i, s in enumerate(todo, 1):
        dest = out / name.format(n=s["n"], id=s["id"])
        if dest.exists() and dest.stat().st_size:
            continue
        body, ctype = _get(s["url"])
        if not ctype.startswith("image/"):
            raise typer.Exit(f"image {s['n']}: server sent {ctype!r}, not an image; stopping")
        dest.write_bytes(body)
        got += 1
        print(f"[{i}/{len(todo)}] {dest.name} {len(body) / 1e6:.1f} MB", flush=True)
        time.sleep(delay)
    print(f"Downloaded {got}, already had {len(todo) - got}, into {out}")


@app.command()
def check(folder: Path, fix: bool = typer.Option(False, help="resize images whose size differs only in scale")):
    """Check each PAGE XML's image exists and has the size its coordinates assume."""
    from PIL import Image

    ok = missing = scaled = wrong = 0
    for xml in sorted(folder.rglob("*.xml")):
        page = ET.parse(xml).getroot().find(".//{*}Page")
        if page is None:
            continue
        img = xml.parent / page.get("imageFilename", "")
        w, h = int(page.get("imageWidth")), int(page.get("imageHeight"))
        if not img.is_file():
            missing += 1
            print(f"missing  {xml.name}: {img.name}")
            continue
        with Image.open(img) as im:
            iw, ih = im.size
            if (iw, ih) == (w, h):
                ok += 1
            elif abs(iw / ih - w / h) < 0.005:
                scaled += 1
                print(f"scaled   {img.name}: {iw}x{ih}, XML expects {w}x{h}" + (" (resized)" if fix else ""))
                if fix:
                    im.resize((w, h), Image.LANCZOS).save(img, quality=95)
            else:
                wrong += 1
                print(f"MISMATCH {img.name}: {iw}x{ih}, XML expects {w}x{h} (different crop or scan)")
    print(f"{ok} match, {scaled} differ only in scale, {wrong} mismatched, {missing} missing")


if __name__ == "__main__":
    app()
