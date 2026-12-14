---
use_cases: [N1]
---

# Prepare your images

The model reads one image at a time, and it reads best when that image shows one page at
a readable size. Scans rarely arrive that way. They may be PDFs, photos of open books with
two pages in each image, or scans of scrolls many times longer than they are wide.

In this guide, you will:

- turn PDFs into one image per page,
- split photos of two-page spreads into single pages,
- cut long scrolls into overlapping tiles,
- check the result before you train on it or transcribe it.

Each step takes a few minutes for a few hundred pages and needs no GPU.

**Prerequisites**

- The environment from [Get started](getting-started.md).
- Your scans in a folder on scratch, for example `/scratch/gpfs/<PI>/<YourFolder>/scans` on Della.
  Replace the path with your scratch folder (see [Get started](getting-started.md)). Scratch has room for scans, and your
  home folder does not.

All commands run on a login or visualization node, or in an
[OnDemand](https://mydella.princeton.edu) session, because `prepare.py` uses only the CPU.
Activate the environment first:

```bash
source job_env.sh
```

`prepare.py` never changes your originals. It writes new images to the folder you name.

## Step 1: Turn PDFs into page images

Give `prepare.py pdf` a PDF, or a folder of PDFs. It writes one sub-folder per PDF, with
one image per page:

```bash
python prepare.py pdf scans/ images/ --dpi 300
```

```text
scans/register_1782.pdf: 214 page(s) -> images/register_1782/
```

The images are named `register_1782_0001.jpg`, `register_1782_0002.jpg` and so on.

- `--dpi 300` is enough for most text. Use 400 for very small script, such as
  interlinear glosses or dense print. The model shrinks large images to its image-size
  limit (`max_pixels` in the config), so higher resolutions only make files bigger.
- `--first` and `--last` convert part of a PDF, for example to try a few pages.
- `--format png` keeps every pixel, at several times the size of JPEG.

/// note | TIFF and microfilm scans
TIFF files need no conversion: every script here reads them. Scans from microfilm or
microfiche are often grayscale with low contrast. Start with them as they are, because
raising the contrast can also remove faint strokes. If you want to try enhanced copies,
compare the two on a few test pages before you convert the whole collection.
///

## Step 2: Split two-page spreads

A photo of an open book shows two pages. Split it, so that each page becomes one example
with one transcription:

```bash
python prepare.py split-spreads spreads/ pages/
```

```text
Split 120 image(s) into pages/
```

Each spread becomes two images, `_1` and `_2`, in reading order. For books read from right
to left, such as Arabic, Hebrew or Syriac, add `--rtl`, so that `_1` is the right-hand
page:

```bash
python prepare.py split-spreads spreads/ pages/ --rtl
```

`prepare.py` looks for the fold near the middle of each image: the strip with no text,
whether it shows as a dark shadow or a light margin. It then cuts in the middle of that
strip, and each page keeps 20 pixels beyond the cut (`--overlap`) so no letter is lost.
Images that are not wider than they are tall, such as covers or single pages, are copied
unchanged.

If it finds no clear fold, it cuts in the middle and tells you how many images that
happened to:

```text
  3 had no clear fold and were cut in the middle: check those pages.
```

Open those pages and check that no text was cut. If the fold sits far from the middle,
widen the search with `--search 0.25`. That looks in the middle half of the image instead
of the middle 30%.

## Step 3: Cut long scrolls into tiles

A scroll or roll may be ten times longer than it is wide. Shrunk to fit the model's image
size, its writing becomes too small to read. Cut it into page-shaped tiles instead:

```bash
python prepare.py tile scrolls/ tiles/ --overlap 0.1
```

```text
scrolls/roll_07.jpg: 9 tiles
```

- Tiles follow the scroll's long side. Each tile is 1.4 times as long as the scroll is
  wide (`--ratio`), about the shape of a page.
- Each tile repeats the last 10% of the previous one (`--overlap`), so a line cut by one
  tile's edge is whole in the next. When you join the transcriptions, remove the
  repeated lines.
- Tiles are numbered `_t001`, `_t002`... from the top, or from the left for horizontal
  scrolls. For horizontal scrolls read from right to left, add `--rtl` to number them
  from the right.
- `roll_07_tiles.json` records each tile's position on the original image, so you can
  put transcriptions or corrections back in place.

Only images at least twice as long as they are wide are tiled (`--min-ratio`); others are
copied unchanged.

/// warning | Tile the training pages the same way
If you train on tiles, transcribe tiles too, cut with the same settings. A model trained
on whole pages reads tiles less well, and the other way around.
///

## Step 4: Check the result

Open a few images from each folder before you go on, in OnDemand's Files app or by
downloading them. Look for:

- pages cut through text, especially the first and last page of each book;
- pages in the wrong order after `--rtl`;
- blank pages and color charts. Delete them, or the model will learn to invent text
  for them.

Then preview what the model will see. `data.py` reads your config and saves a few
training images to `checks/preview/`, cropped and resized as they will go into the model:

```bash
python data.py <config.yaml>
```

Replace `<config.yaml>` with your config, for example `configs/htr_folder_example.yaml`.
See [Prepare your data](data.md) for the folder layout it expects.

## Next steps

- `pdf`, `split-spreads` and `tile` turn your scans into one readable image per page.
- They write new images and never change your originals.
- Check the result before you train or transcribe, especially pages flagged as having no
  clear fold.

Then go on to:

- [Prepare your data](data.md), to pair the images with transcriptions for training.
- [Transcribe a whole collection](whole-collection.md), to run a trained model on all of
  them.
