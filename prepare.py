"""Get scans into the shape the model reads best: one page per image, not too large.

Three commands; each reads a file or a folder and writes new images, leaving the originals as they are.

    # PDFs -> one image per page (out/<pdf name>/<pdf name>_0001.jpg, ...)
    python prepare.py pdf scans/ images/ --dpi 300

    # Photos of two-page spreads -> one image per page, in reading order
    python prepare.py split-spreads spreads/ pages/            # left page first
    python prepare.py split-spreads spreads/ pages/ --rtl      # right page first (Arabic, Hebrew, Syriac...)

    # Long scrolls or rolls -> overlapping tiles about the shape of a page
    python prepare.py tile scrolls/ tiles/ --overlap 0.1
    python prepare.py tile scrolls/ tiles/ --rtl               # horizontal scroll read right to left

Runs on the CPU: use a login or visualization node, or OnDemand. See docs/preparing-images.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from PIL import Image, ImageFilter, ImageOps

from data import IMAGE_EXTENSIONS

Image.MAX_IMAGE_PIXELS = None  # scroll scans can be larger than Pillow's safety limit

app = typer.Typer(add_completion=False, help=__doc__, rich_markup_mode=None)


def _inputs(src: Path, extensions) -> list[Path]:
    if src.is_file():
        return [src]
    return sorted(p for p in src.rglob("*") if p.suffix.lower() in extensions and not p.name.startswith("."))


def _open(path: Path) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(path))  # phone photos: apply the rotation the camera recorded
    return img.convert("RGB") if img.mode not in ("RGB", "L") else img


def _save(img: Image.Image, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() in (".jpg", ".jpeg"):
        img.save(out, quality=95)
    else:
        img.save(out)


def _out_path(path: Path, src: Path, dst: Path, suffix: str, ext: str | None = None) -> Path:
    rel = path.relative_to(src) if src.is_dir() else Path(path.name)
    ext = ext or (path.suffix.lower() if path.suffix.lower() in (".jpg", ".jpeg", ".png") else ".png")
    return dst / rel.parent / f"{rel.stem}{suffix}{ext}"


@app.command()
def pdf(
    src: Path = typer.Argument(..., help="A PDF, or a folder of PDFs (sub-folders included)"),
    dst: Path = typer.Argument(..., help="Folder for the page images: one sub-folder per PDF"),
    dpi: int = typer.Option(300, help="Resolution. 300 is plenty for text; use 400 for very small script"),
    fmt: str = typer.Option("jpg", "--format", help="jpg (smaller) or png (lossless)"),
    first: int = typer.Option(None, help="First page to convert (1-based)"),
    last: int = typer.Option(None, help="Last page to convert"),
):
    """Render each page of each PDF as an image."""
    import pypdfium2 as pdfium

    for path in _inputs(src, {".pdf"}):
        doc = pdfium.PdfDocument(path)
        rel = path.relative_to(src).with_suffix("") if src.is_dir() else Path(path.stem)
        pages = range((first or 1) - 1, min(last or len(doc), len(doc)))
        for i in pages:
            img = doc[i].render(scale=dpi / 72).to_pil()
            _save(img, dst / rel / f"{path.stem}_{i + 1:04d}.{fmt}")
        print(f"{path}: {len(pages)} page(s) -> {dst / rel}/")
        doc.close()


def find_gutter(img: Image.Image, search: float = 0.15) -> tuple[int, bool]:
    """x of the fold between two pages, and whether it was found (False: the middle was used).

    Looks in the middle band of the image for the column of pixels with the least detail
    (no text, whether the fold shows as a dark shadow or a light margin)."""
    small = img.convert("L")
    scale = min(1.0, 1000 / small.width)
    small = small.resize((max(1, int(small.width * scale)), max(1, int(small.height * scale))))
    edges = small.filter(ImageFilter.FIND_EDGES)
    w, h = edges.size
    px = edges.load()
    top, bottom = int(h * 0.1), int(h * 0.9)  # skip the top and bottom, where book edges and rulers sit
    profile = [sum(px[x, y] for y in range(top, bottom, 2)) for x in range(w)]
    lo, hi = int(w * (0.5 - search)), int(w * (0.5 + search))
    band = profile[lo:hi]
    typical = sorted(band)[len(band) // 2]
    quiet = 0.5 * typical
    x = lo + band.index(min(band))
    found = typical > 0 and profile[x] < 0.2 * typical  # a clear valley, not just the least busy column of text
    if found:  # cut in the middle of the empty strip (fold plus margins), as far from text as possible
        a = b = x
        while a > lo and profile[a - 1] < quiet:
            a -= 1
        while b < hi - 1 and profile[b + 1] < quiet:
            b += 1
        x = (a + b) // 2
    return (round(x / scale) if found else img.width // 2), found


@app.command("split-spreads")
def split_spreads(
    src: Path = typer.Argument(..., help="An image, or a folder of images (sub-folders included)"),
    dst: Path = typer.Argument(..., help="Folder for the single pages"),
    rtl: bool = typer.Option(False, "--rtl", help="Right-to-left books: the right-hand page comes first"),
    search: float = typer.Option(0.15, help="How far from the middle to look for the fold, as a share of the width"),
    min_ratio: float = typer.Option(1.1, help="Only split images at least this much wider than tall; copy the rest"),
    overlap: int = typer.Option(20, help="Pixels each page keeps beyond the fold, so no letters are cut"),
):
    """Split photos of open books into one image per page, named _1 and _2 in reading order."""
    middle = 0
    paths = _inputs(src, IMAGE_EXTENSIONS)
    for path in paths:
        img = _open(path)
        if img.width < min_ratio * img.height:  # a single page (cover, foldout...): keep as it is
            _save(img, _out_path(path, src, dst, ""))
            continue
        x, found = find_gutter(img, search)
        middle += not found
        left = img.crop((0, 0, min(img.width, x + overlap), img.height))
        right = img.crop((max(0, x - overlap), 0, img.width, img.height))
        first_page, second_page = (right, left) if rtl else (left, right)
        _save(first_page, _out_path(path, src, dst, "_1"))
        _save(second_page, _out_path(path, src, dst, "_2"))
    print(f"Split {len(paths)} image(s) into {dst}/")
    if middle:
        print(f"  {middle} had no clear fold and were cut in the middle: check those pages.")


@app.command()
def tile(
    src: Path = typer.Argument(..., help="An image, or a folder of images (sub-folders included)"),
    dst: Path = typer.Argument(..., help="Folder for the tiles"),
    ratio: float = typer.Option(1.4, help="Length of each tile along the scroll, as a multiple of its width"),
    overlap: float = typer.Option(0.1, help="Share of each tile repeated in the next, so no line is lost"),
    rtl: bool = typer.Option(False, "--rtl", help="Horizontal scrolls read right to left: number tiles from the right"),
    min_ratio: float = typer.Option(2.0, help="Only tile images at least this many times longer than wide"),
):
    """Cut long scrolls into overlapping, page-shaped tiles, numbered in reading order.

    Also writes <name>_tiles.json with each tile's box on the original image, to put
    transcriptions back in place."""
    for path in _inputs(src, IMAGE_EXTENSIONS):
        img = _open(path)
        w, h = img.size
        vertical = h >= w  # the scroll runs along its longer side
        long_side, short_side = (h, w) if vertical else (w, h)
        if long_side < min_ratio * short_side:
            _save(img, _out_path(path, src, dst, ""))
            continue
        size = min(long_side, round(short_side * ratio))
        step = max(1, round(size * (1 - overlap)))
        starts = list(range(0, max(1, long_side - size) + 1, step))
        if starts[-1] + size < long_side:
            starts.append(long_side - size)  # the last tile ends at the edge
        boxes = [(0, s, w, s + size) if vertical else (s, 0, s + size, h) for s in starts]
        if rtl and not vertical:
            boxes.reverse()
        record = []
        for i, box in enumerate(boxes, 1):
            out = _out_path(path, src, dst, f"_t{i:03d}")
            _save(img.crop(box), out)
            record.append({"tile": out.name, "box": list(box)})
        json_path = _out_path(path, src, dst, "_tiles", ".json")
        json_path.write_text(json.dumps({"image": str(path), "size": [w, h], "tiles": record}, indent=1) + "\n")
        print(f"{path}: {len(boxes)} tiles")


if __name__ == "__main__":
    app()
