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
    # ground truth made on resized/cropped copies (OICEN CodWorm, MB): fetch the images,
    # then find each page's scale and offset and write aligned PAGE XML (one file per image)
    python handrit.py fetch "AM 242 fol" data/oicen/gt_aligned/CodWorm --name "{n:04d}.jpg" \
        --only 9-59,62-69,82-129,148-159,164-165,178-181
    python handrit.py align data/oicen/gt/CodWorm data/oicen/gt_aligned/CodWorm data/oicen/gt_aligned/CodWorm
    python handrit.py align data/oicen/gt/MB data/oicen/gt_aligned/MB data/oicen/gt_aligned/MB \
        --number "fol-(\\d+)" --aspect 1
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


# --------------------------------------------------------------------------- #
# align: ground truth made on resized/cropped copies of the handrit images
# --------------------------------------------------------------------------- #
PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"


def _ink(img, long_side: int):
    """Ink density of a page image, downscaled so its long side is `long_side` px."""
    import numpy as np
    from PIL import ImageFilter

    k = max(img.size) / long_side
    g = img.resize((round(img.width / k), round(img.height / k)), 4)  # 4 = BOX
    bg = g.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(12))
    return np.clip(np.asarray(bg, np.float32) - np.asarray(g, np.float32), 0, None), k


def _ncc(img, tpl):
    """Normalised cross-correlation of tpl at every position where it fits inside img."""
    import numpy as np

    th, tw = tpl.shape
    if th > img.shape[0] or tw > img.shape[1]:
        return None
    t = tpl - tpl.mean()
    H, W = img.shape[0] + th, img.shape[1] + tw
    num = np.fft.irfft2(np.fft.rfft2(img, (H, W)) * np.conj(np.fft.rfft2(t, (H, W))), (H, W))
    num = num[: img.shape[0] - th + 1, : img.shape[1] - tw + 1]

    def box(a):
        c = np.pad(a.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return c[th:, tw:] - c[:-th, tw:] - c[th:, :-tw] + c[:-th, :-tw]

    var = np.clip(box(img**2) - box(img) ** 2 / tpl.size, 1e-6, None)
    return num / (np.sqrt((t**2).sum()) * np.sqrt(var))


def _band_template(baselines, xh, fx, fy):
    """Mask of the x-height band above each baseline, scaled by (fx, fy); returns mask and its PAGE origin."""
    import numpy as np
    from PIL import Image, ImageDraw

    pts = np.concatenate([np.array(b) for b in baselines])
    x0, y0 = pts[:, 0].min() - xh, pts[:, 1].min() - 1.5 * xh
    x1, y1 = pts[:, 0].max() + xh, pts[:, 1].max() + 0.5 * xh
    im = Image.new("L", (max(1, round((x1 - x0) * fx)), max(1, round((y1 - y0) * fy))), 0)
    d = ImageDraw.Draw(im)
    for b in baselines:
        top = [((x - x0) * fx, (y - xh - y0) * fy) for x, y in b]
        bot = [((x - x0) * fx, (y - y0) * fy) for x, y in reversed(b)]
        d.polygon(top + bot, fill=1)
    return np.asarray(im, np.float32), (x0, y0)


def fit_page(baselines, page_size, img, scale: float = 0, aspect: float = 0) -> dict:
    """Find sx, sy, tx, ty mapping PAGE coordinates onto `img` (x' = sx*x + tx, y' = sy*y + ty).

    Matches the band just above each transcribed baseline against the ink in the image:
    a coarse search over scale and aspect ratio (sy/sx), then a finer one around the best match.
    A non-zero `scale` (sx) or `aspect` is held fixed instead of searched.
    """
    import numpy as np

    ys = sorted(b[0][1] for b in baselines)
    gaps = [g for g in np.diff(ys) if g > 5]
    xh = 0.45 * (float(np.median(gaps)) if gaps else 50.0)
    smax = 1.05 * min(img.width / page_size[0], img.height / page_size[1])

    def search(ink, k, scales, ratios, best):
        for sx in scales:
            for r in ratios:
                tpl, (x0, y0) = _band_template(baselines, xh, sx / k, sx * r / k)
                m = _ncc(ink, tpl)
                if m is None:
                    continue
                i = np.unravel_index(int(np.argmax(m)), m.shape)
                if m[i] > best["score"]:
                    best = {"score": float(m[i]), "sx": sx, "sy": sx * r,
                            "tx": i[1] * k - sx * x0, "ty": i[0] * k - sx * r * y0}  # fmt: skip
        return best

    def grid(fixed, around, half, steps):
        return [fixed] if fixed else around * np.exp(np.linspace(-half, half, steps))

    ink, k = _ink(img, 600)
    scales = [scale] if scale else smax * np.exp(np.arange(np.log(0.45), 0, np.log(1.025)))
    best = search(ink, k, scales, grid(aspect, 1.0, 0.08, 9), {"score": -1.0})
    if best["score"] < 0:
        return best
    ink, k = _ink(img, 1600)
    return search(ink, k, grid(scale, best["sx"], 0.02, 5), grid(aspect, best["sy"] / best["sx"], 0.01, 5),
                  {"score": -1.0})  # fmt: skip


@app.command()
def align(
    gt: Path = typer.Argument(..., help="folder of PAGE XML made on resized/cropped copies of the images"),
    images: Path = typer.Argument(..., help="folder of the downloaded handrit images"),
    out: Path = typer.Argument(..., help="where to write the aligned PAGE XML"),
    name: str = typer.Option("{n:04d}.jpg", help="image file name in IMAGES; {n} is the handrit image number"),
    number: str = typer.Option(r"(\d+)[a-z]?$", help="regex on the XML file stem whose group 1 is the image number"),
    min_score: float = typer.Option(0.25, help="pages that match worse than this are not written"),
    only: str = typer.Option("", help="comma-separated image numbers to align (default: all with an image)"),
    scale: float = typer.Option(0, help="fix the x scale (image px per PAGE px) instead of searching it"),
    aspect: float = typer.Option(0, help="fix the y/x scale ratio instead of searching it (1 = no stretch)"),
):
    """Map PAGE coordinates onto the full handrit images and write aligned copies.

    Several XML files for the same image (e.g. one per column) are merged into one file
    per image, regions in file-name order. Scores go to OUT/align_scores.tsv.
    """
    import os

    import numpy as np
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    ET.register_namespace("", PAGE_NS)
    groups: dict[int, list[Path]] = {}
    for xml in sorted(gt.glob("*.xml"), key=lambda p: (len(p.name), p.name)):
        m = re.search(number, xml.stem)
        if m and ET.parse(xml).getroot().find(".//{*}Page") is not None:
            groups.setdefault(int(m.group(1)), []).append(xml)
    want = {int(x) for x in only.split(",") if x}
    out.mkdir(parents=True, exist_ok=True)
    rows, written = [], 0
    for n in sorted(groups):
        img_path = images / name.format(n=n)
        if (want and n not in want) or not img_path.is_file():
            continue
        with Image.open(img_path) as im:
            gray = im.convert("L")
        merged, scores = None, []
        for xml in groups[n]:
            tree = ET.parse(xml)
            page = tree.getroot().find(f"{{{PAGE_NS}}}Page")
            bls = [[tuple(map(float, q.split(","))) for q in b.get("points").split()]
                   for b in page.iter(f"{{{PAGE_NS}}}Baseline")]  # fmt: skip
            size = (int(page.get("imageWidth")), int(page.get("imageHeight")))
            f = fit_page(bls, size, gray, scale, aspect) if bls else {"score": -1.0}
            scores.append(f["score"])
            rows.append([xml.name, n, f"{f['score']:.3f}"] + [f"{f.get(v, 0):.4f}" for v in ("sx", "sy", "tx", "ty")])
            print("\t".join(map(str, rows[-1])), flush=True)
            if f["score"] < min_score:
                continue
            A = np.array([[f["sx"], 0, f["tx"]], [0, f["sy"], f["ty"]]])
            for el in page.iter():
                if el.get("points"):
                    p = np.array([tuple(map(float, q.split(","))) for q in el.get("points").split()])
                    p = p @ A[:, :2].T + A[:, 2]
                    p = np.clip(np.rint(p), 0, [gray.width - 1, gray.height - 1]).astype(int)
                    el.set("points", " ".join(f"{x},{y}" for x, y in p))
            if merged is None:
                merged = tree
                mp = page
                mp.set("imageFilename", os.path.relpath(img_path, out))
                mp.set("imageWidth", str(gray.width))
                mp.set("imageHeight", str(gray.height))
                for ro in mp.findall(f"{{{PAGE_NS}}}ReadingOrder"):
                    mp.remove(ro)
            else:
                ids = {el.get("id") for el in mp.iter() if el.get("id")}
                for region in page.findall(f"{{{PAGE_NS}}}TextRegion"):
                    for el in region.iter():  # keep ids unique in the merged page
                        if el.get("id") in ids:
                            el.set("id", f"{el.get('id')}_{xml.stem}")
                    mp.append(region)
        if merged is not None:
            merged.write(out / f"{Path(name.format(n=n)).stem}.xml", encoding="UTF-8", xml_declaration=True)
            written += 1
    with open(out / "align_scores.tsv", "a") as fh:
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    bad = sum(float(r[2]) < min_score for r in rows)
    print(f"Wrote {written} aligned page(s) to {out}; {bad} of {len(rows)} XML file(s) scored below {min_score}")


if __name__ == "__main__":
    app()
