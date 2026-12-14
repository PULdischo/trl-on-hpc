"""Read ALTO and PAGE XML transcriptions (eScriptorium, Transkribus, Kraken, OCR-D, HTR-United).

Each XML file describes one page image: its text regions, the lines in each region,
the coordinates of every line, and the transcribed text. ``parse_xml`` reads either
format into the same simple structure, and ``xml_rows`` turns a folder of XML files
into training rows at the granularity you choose:

* ``page``   – the whole page image → all its text (lines joined by newlines)
* ``region`` – each text region (column, marginal note, ...) cropped → its text
* ``line``   – each line cropped → its text (the classic HTR training unit)
"""

from __future__ import annotations

import fnmatch
import re
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif", ".webp", ".jp2"}
SPLIT_NAMES = {
    "train": "train", "training": "train",
    "val": "eval", "valid": "eval", "validation": "eval", "dev": "eval", "eval": "eval",
    "test": "test", "testing": "test",
}  # fmt: skip


@dataclass
class Line:
    text: str
    bbox: tuple[int, int, int, int] | None  # x0, y0, x1, y1 in page pixels
    type: str | None = None
    polygon: list[float] | None = None  # outline of the line: x0, y0, x1, y1, ...
    el: object = field(default=None, repr=False, compare=False)  # its XML element, for set_line_text


@dataclass
class Region:
    bbox: tuple[int, int, int, int] | None
    type: str | None = None
    lines: list[Line] = field(default_factory=list)


@dataclass
class Page:
    xml_path: Path
    image_name: str | None  # as written in the XML
    width: int | None  # page size the coordinates refer to
    height: int | None
    regions: list[Region] = field(default_factory=list)
    image_path: Path | None = None  # filled in by xml_rows
    tree: object = field(default=None, repr=False, compare=False)  # the parsed XML, for save_page

    @property
    def text(self) -> str:
        blocks = ["\n".join(line.text for line in r.lines if line.text) for r in self.regions]
        return "\n\n".join(b for b in blocks if b)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(el, name):
    return [c for c in el if _local(c.tag) == name]


def _descendants(el, name):
    return [c for c in el.iter() if _local(c.tag) == name]


def _first(el, name):
    found = _descendants(el, name)
    return found[0] if found else None


def _points(points: str | None) -> list[float] | None:
    nums = [float(n) for n in re.split(r"[\s,]+", (points or "").strip()) if n]
    return nums if len(nums) >= 6 else None  # at least a triangle


def _points_bbox(points: str | None):
    """'x,y x,y ...' (PAGE) or 'x y x y ...' (ALTO) -> bounding box."""
    if not points:
        return None
    nums = [float(n) for n in re.split(r"[\s,]+", points.strip()) if n]
    if len(nums) < 4:
        return None
    xs, ys = nums[0::2], nums[1::2]
    return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


def _alto_bbox(el):
    try:
        x, y = float(el.get("HPOS")), float(el.get("VPOS"))
        w, h = float(el.get("WIDTH")), float(el.get("HEIGHT"))
        if w > 0 and h > 0:
            return (int(x), int(y), int(x + w), int(y + h))
    except (TypeError, ValueError):
        pass
    polygon = _first(el, "Polygon")
    return _points_bbox(polygon.get("POINTS")) if polygon is not None else None


def _alto_line_text(tl) -> str:
    """Join a TextLine's String elements. eScriptorium writes one String per line;
    word-level ALTO either has <SP/> elements between words, or (without them) we put a
    space only where there is a visible gap between word boxes, so "worden ;" -> "worden;".
    """
    items = [c for c in tl if _local(c.tag) in ("String", "SP", "HYP")]
    has_sp = any(_local(c.tag) == "SP" for c in items)
    text, prev = "", None
    for c in items:
        tag = _local(c.tag)
        if tag == "SP":
            text += " "
            continue
        content = c.get("CONTENT", "-" if tag == "HYP" else "")
        if prev is not None and not has_sp and tag == "String":
            gap = None
            try:
                gap = float(c.get("HPOS")) - (float(prev.get("HPOS")) + float(prev.get("WIDTH")))
                height = max(float(c.get("HEIGHT") or 0), float(prev.get("HEIGHT") or 0), 1.0)
            except (TypeError, ValueError):
                pass
            text += " " if gap is None or gap > 0.15 * height else ""
        text += content
        prev = c
    return re.sub(r" +", " ", text).strip()


def parse_alto(root, xml_path: Path) -> Page:
    unit = _first(root, "MeasurementUnit")
    if unit is not None and (unit.text or "").strip() not in ("", "pixel"):
        raise ValueError(f"MeasurementUnit is {unit.text!r}; only 'pixel' coordinates are supported")
    file_name = _first(root, "fileName")
    page_el = _first(root, "Page")
    tags = {t.get("ID"): t.get("LABEL") for t in root.iter() if t.get("LABEL") is not None and t.get("ID")}

    def label(el):
        refs = (el.get("TAGREFS") or "").split()
        return next((tags[r] for r in refs if r in tags), None)

    page = Page(
        xml_path=xml_path,
        image_name=(file_name.text or "").strip() if file_name is not None else None,
        width=int(float(page_el.get("WIDTH"))) if page_el is not None and page_el.get("WIDTH") else None,
        height=int(float(page_el.get("HEIGHT"))) if page_el is not None and page_el.get("HEIGHT") else None,
    )
    for block in _descendants(root, "TextBlock"):
        region = Region(bbox=_alto_bbox(block), type=label(block))
        for tl in _descendants(block, "TextLine"):
            shape = _children(tl, "Shape")
            polygon = _first(shape[0], "Polygon") if shape else None
            region.lines.append(Line(text=_alto_line_text(tl), bbox=_alto_bbox(tl), type=label(tl),
                                     polygon=_points(polygon.get("POINTS")) if polygon is not None else None,
                                     el=tl))
        page.regions.append(region)
    return page


def _page_text(el) -> str | None:
    """Text of a PAGE element from its own TextEquiv (lowest @index wins)."""
    equivs = _children(el, "TextEquiv")
    if not equivs:
        return None
    equivs.sort(key=lambda e: int(e.get("index", 0) or 0))
    uni = _first(equivs[0], "Unicode")
    return uni.text if uni is not None and uni.text else ""


def _page_type(el) -> str | None:
    if el.get("type"):
        return el.get("type")
    m = re.search(r"structure\s*\{[^}]*type:\s*([^;}]+)", el.get("custom", ""))
    return m.group(1).strip() if m else None


def parse_page(root, xml_path: Path) -> Page:
    page_el = _first(root, "Page")
    if page_el is None:
        raise ValueError("no <Page> element")
    page = Page(
        xml_path=xml_path,
        image_name=page_el.get("imageFilename"),
        width=int(page_el.get("imageWidth")) if page_el.get("imageWidth") else None,
        height=int(page_el.get("imageHeight")) if page_el.get("imageHeight") else None,
    )
    regions = {}
    for tr in _descendants(page_el, "TextRegion"):
        coords = _first(tr, "Coords")
        region = Region(bbox=_points_bbox(coords.get("points")) if coords is not None else None, type=_page_type(tr))
        for tl in _children(tr, "TextLine"):
            text = _page_text(tl)
            if text is None:  # no line-level text: join the words
                text = " ".join(t for w in _children(tl, "Word") if (t := _page_text(w)))
            c = _children(tl, "Coords")
            points = c[0].get("points") if c else None
            region.lines.append(Line(text=text.strip(), bbox=_points_bbox(points), type=_page_type(tl),
                                     polygon=_points(points), el=tl))
        regions[tr.get("id")] = region

    # Follow the explicit reading order when there is one, else document order.
    order = []
    ro = _first(page_el, "ReadingOrder")
    if ro is not None:
        refs = [r for r in ro.iter() if _local(r.tag) in ("RegionRefIndexed", "RegionRef")]
        refs.sort(key=lambda r: int(r.get("index", 0) or 0) if _local(r.tag) == "RegionRefIndexed" else 0)
        order = [r.get("regionRef") for r in refs if r.get("regionRef") in regions]
    order += [rid for rid in regions if rid not in order]
    page.regions = [regions[rid] for rid in order]
    return page


def parse_xml(path: Path) -> Page | None:
    """Parse one ALTO or PAGE file. Returns None for other XML (e.g. a METS file)."""
    tree = ET.parse(path)
    root = tree.getroot()
    kind = _local(root.tag)
    page = parse_alto(root, path) if kind == "alto" else parse_page(root, path) if kind == "PcGts" else None
    if page is not None:
        page.tree = tree
    return page


# --------------------------------------------------------------------------- #
# Writing transcriptions back (for import into eScriptorium or Transkribus)
# --------------------------------------------------------------------------- #
_PAGE_AFTER_TEXTEQUIV = ("TextStyle", "UserDefined", "Labels")  # PAGE schema: TextEquiv comes before these


def set_line_text(line: Line, text: str) -> None:
    """Replace a line's transcription in the parsed XML. IDs and coordinates are kept, so
    eScriptorium and Transkribus match the text to their own lines on import."""
    el = line.el
    ns = el.tag[: el.tag.index("}") + 1] if el.tag.startswith("{") else ""
    if _children(el, "Coords"):  # PAGE (an ALTO TextLine has its box in attributes instead)
        for old in _children(el, "TextEquiv"):
            el.remove(old)
        equiv = ET.Element(f"{ns}TextEquiv")
        ET.SubElement(equiv, f"{ns}Unicode").text = text
        after = [i for i, c in enumerate(el) if _local(c.tag) in _PAGE_AFTER_TEXTEQUIV]
        el.insert(after[0] if after else len(el), equiv)
    else:  # ALTO: one String for the whole line, with the line's box
        for old in [c for c in el if _local(c.tag) in ("String", "SP", "HYP")]:
            el.remove(old)
        string = ET.Element(f"{ns}String", {"CONTENT": text})
        for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT"):
            if el.get(k) is not None:
                string.set(k, el.get(k))
        shape = [i for i, c in enumerate(el) if _local(c.tag) == "Shape"]
        el.insert(shape[-1] + 1 if shape else 0, string)
    line.text = text


def save_page(page: Page, out: Path) -> None:
    """Write the page's XML, with any set_line_text changes, to `out`."""
    root = page.tree.getroot()
    ET.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    if root.tag.startswith("{"):  # keep the default namespace instead of writing ns0: prefixes
        ET.register_namespace("", root.tag[1 : root.tag.index("}")])
    out.parent.mkdir(parents=True, exist_ok=True)
    page.tree.write(out, encoding="utf-8", xml_declaration=True)


# --------------------------------------------------------------------------- #
# Folder -> training rows
# --------------------------------------------------------------------------- #
def _matches_type(t: str | None, patterns: list[str] | None) -> bool:
    # "MainZone" matches "MainZone#1" and "MainZone:column"; "*" wildcards also work.
    t = t or ""
    return any(fnmatch.fnmatch(t, p) or re.split(r"[#:]", t)[0] == p for p in patterns or [])


def _keep_region(region: Region, include, exclude) -> bool:
    if include and not _matches_type(region.type, include):
        return False
    return not (exclude and _matches_type(region.type, exclude))


def _split_of(path: Path, root: Path) -> str | None:
    for part in path.relative_to(root).parts[:-1]:
        if part.lower() in SPLIT_NAMES:
            return SPLIT_NAMES[part.lower()]
    return None


def _junk(p: Path) -> bool:
    # macOS zip leftovers: "._name" files and __MACOSX folders
    return p.name.startswith("._") or "__MACOSX" in p.parts


def find_pages(data_cfg: dict) -> list[Page]:
    """Parse every ALTO/PAGE file under data.path and find the image each one describes."""
    root = Path(data_cfg["path"])
    image_dir = Path(data_cfg["image_path"]) if data_cfg.get("image_path") else None
    exclude_files = data_cfg.get("xml_exclude", [])

    by_name, by_stem = {}, {}
    for base in [root] + ([image_dir] if image_dir else []):
        for p in sorted(base.rglob("*")):
            if p.suffix.lower() in IMAGE_SUFFIXES and not _junk(p):
                by_name.setdefault(p.name, p)
                by_stem.setdefault(p.stem, p)

    pages, skipped, seen_images = [], [], {}
    for xml in sorted(root.rglob("*.xml"), key=lambda p: (len(p.name), str(p))):
        if _junk(xml) or any(fnmatch.fnmatch(xml.name, pat) for pat in exclude_files):
            continue
        try:
            page = parse_xml(xml)
        except (ET.ParseError, ValueError) as e:
            skipped.append(f"{xml}: {e}")
            continue
        if page is None:  # METS or other XML
            continue

        image = None
        if page.image_name:
            name = page.image_name.replace("\\", "/")
            for cand in (xml.parent / name, xml.parent.parent / name, root / name, *([image_dir / name] if image_dir else [])):
                if cand.is_file():
                    image = cand
                    break
            image = image or by_name.get(Path(name).name) or by_stem.get(Path(name).stem)
        image = image or by_stem.get(xml.stem)
        if image is None:
            why = f"image {page.image_name!r} not found" if page.image_name else (
                f"the XML names no image and there is no image called {xml.stem}.*")
            skipped.append(f"{xml}: {why}. Set data.image_path if the images are in another folder")
            continue
        if image in seen_images:  # e.g. HTR-United's extra *.chocomufin.xml versions of a page
            skipped.append(f"{xml}: same image as {seen_images[image].name}, skipped")
            continue
        seen_images[image] = xml
        page.image_path = image
        pages.append(page)

    if skipped:
        warnings.warn(f"Skipped {len(skipped)} XML file(s), e.g.:\n  " + "\n  ".join(skipped[:5]))
    if not pages:
        raise ValueError(f"No ALTO or PAGE XML files with matching images found under {root}")
    return pages


def page_split(page: Page, root: Path) -> str | None:
    return _split_of(page.xml_path, root)


def _row(page: Page, text: str, bbox, polygon, pad: int, mask: bool, size, ref: str) -> dict:
    crop = None
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        crop = [max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad]
    return {"image": str(page.image_path), "crop": crop, "polygon": polygon if mask else None,
            "page_size": size, "response": text, "source": ref}  # fmt: skip


def line_row(page: Page, line: Line, data_cfg: dict) -> dict:
    """The model input for one line, cropped and masked exactly as in training (for predict.py --xml)."""
    size = [page.width, page.height] if page.width and page.height else None
    return _row(page, "", line.bbox, line.polygon, data_cfg.get("crop_padding", 8), data_cfg.get("mask_lines", True),
                size, str(page.xml_path))  # fmt: skip


def page_to_rows(page: Page, data_cfg: dict) -> list[dict]:
    """Turn one page into training rows (columns: image, crop, page_size, response, source)."""
    unit = data_cfg.get("unit", "page")
    include, exclude = data_cfg.get("include_types"), data_cfg.get("exclude_types")
    min_chars = data_cfg.get("min_chars", 1)
    pad = data_cfg.get("crop_padding", 8)
    mask = data_cfg.get("mask_lines", True)
    size = [page.width, page.height] if page.width and page.height else None
    try:  # the XML file, relative to data.path: a stable reference for the manifest
        ref = str(page.xml_path.resolve().relative_to(Path(data_cfg["path"]).resolve()))
    except ValueError:
        ref = str(page.xml_path)
    regions = [r for r in page.regions if _keep_region(r, include, exclude)]
    # char_map: {from: to}, to bring one source's transcription conventions in line with
    # another's (e.g. OICEN writes ꞇ ı ſ where Bifrost writes t i s)
    char_map = data_cfg.get("char_map") or {}

    def row(text, bbox=None, polygon=None):
        for a, b in char_map.items():
            text = text.replace(a, b)
        return _row(page, text, bbox, polygon, pad, mask, size, ref)

    if unit == "page":
        text = Page(page.xml_path, None, None, None, regions).text
        return [row(text)] if len(text) >= min_chars else []
    if unit == "region":
        out = []
        for r in regions:
            text = "\n".join(line.text for line in r.lines if line.text)
            if r.bbox and len(text) >= min_chars:
                out.append(row(text, r.bbox))
        return out
    if unit == "line":
        return [row(line.text, line.bbox, line.polygon)
                for r in regions for line in r.lines if line.bbox and len(line.text) >= min_chars]
    raise ValueError(f"data.unit must be page, region or line, got {unit!r}")
