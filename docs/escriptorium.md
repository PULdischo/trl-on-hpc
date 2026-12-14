---
use_cases: [N3, M1, M2]
---

# Correct in eScriptorium and train again

Correcting a transcription is much faster than typing one. This makes a useful cycle:
transcribe pages with your model, correct them by hand in
[eScriptorium](https://escriptorium.fr), and train again on the corrected pages. Each
round gives you a better model and more training data.

In this guide, you will:

- transcribe eScriptorium pages with a line-level model and write the text back into
  their ALTO or PAGE XML,
- import that text into eScriptorium to correct it,
- train again on the corrected pages, scored on the same test pages as before.

**Prerequisites**

- A line-level model trained on your eScriptorium export: Route A of the
  [walkthrough](walkthrough.md#route-a-your-escriptorium-transcriptions), with `unit: line`.
- New pages in eScriptorium, segmented into regions and lines but not yet transcribed.
  eScriptorium's own segmentation model does this. The model here reads lines; it does not
  find them.

## Step 1: Export the new pages

In eScriptorium, open the document, select the new pages, and click *Export*. Choose
**ALTO** (or PAGE), and tick **Include images**, as for the export in the walkthrough.
The pages have lines but no text yet, and that is fine.

Copy the export to the cluster and unzip it. Run this on your own computer, replacing
`<YourNetID>` with your NetID and the path with your scratch folder:

```bash
scp export_new_pages.zip <YourNetID>@della.princeton.edu:/scratch/gpfs/<PI>/<YourFolder>/trl-on-hpc/data/
```

Then, on the cluster:

```bash
unzip data/export_new_pages.zip -d data/new_pages
```

## Step 2: Transcribe the lines

Give `predict.py` the folder with `--xml`. It reads every line in every XML file, crops it
from the page image the same way as in training, transcribes it, and writes a copy of
each XML file with the text filled in:

```bash
sbatch predict.slurm <config.yaml> --adapter outputs/<run>/final --xml data/new_pages
```

Replace `<config.yaml>` with the config you trained with and `<run>` with your training
run. The log ends with something like:

```text
Transcribed 1874 lines on 62 pages in 412 s; wrote XML to data/new_pages_transcribed
```

The copies in `data/new_pages_transcribed/` keep everything else from the export: every
line and region ID, every coordinate, and the reading order. Only the text changes. The
same `include_types` and `exclude_types` from the config apply, so regions you left out of
training, such as marginalia, are left empty.

For hundreds of pages, run it as a job array; see
[Transcribe a whole collection](whole-collection.md).

## Step 3: Import the text into eScriptorium

Zip the transcribed XML files. The images are already in eScriptorium, so they are not
needed:

```bash
cd data/new_pages_transcribed && zip -r ../new_pages_transcribed.zip . && cd -
```

Download the zip to your computer, for example with OnDemand's Files app. In eScriptorium,
open the document and import it as transcriptions in XML format. Give the import a new
transcription name, such as `model-round1`, so it does not overwrite another
transcription. eScriptorium matches each file to its page by the image file name.

/// warning | Try one page first
We have checked that the written files keep the IDs, coordinates and regions of the export
unchanged. We have not yet tested the import against every eScriptorium version. Import
one page first, and check that the text sits on the existing lines rather than on a second
set of lines.
///

## Step 4: Correct the pages

Correct the `model-round1` transcription in eScriptorium. Correct to the same transcription
rules as your training pages, because the model learns whatever the corrections show; see
[Choose your transcription conventions](guidance/conventions.md).

Pages where the model did worst are worth correcting first. The `.jsonl` file that Step 2
wrote lists every line with its token count, and `--verify`
([Check transcriptions without ground truth](using-models.md#check-transcriptions-without-ground-truth-optional))
ranks pages by how likely they are to contain errors.

## Step 5: Train again, scored on the same test pages

Export the corrected pages as in Step 1, choosing the corrected transcription, and add
them to your training data.

Before you train, fix your test pages. With no split folders, pages are assigned at random
to training and test, so adding pages changes which pages are in the test set. Scores from
two rounds would then not be comparable. Instead, put the pages in folders:

```text
data/letters/
├── train/      # every page you train on, including the corrected pages
└── test/       # the same test pages in every round
```

Pages in folders named `train/`, `val/` and `test/` stay in that split. Keep `test/`
unchanged from round to round, and never correct model output for a test page: test pages
should be transcribed from scratch, or they will favor the model that produced them.

Then train and score as in the
[walkthrough](walkthrough.md#step-6-train). Compare the new test score with the old one.
In our experiments, scores kept improving up to 10,000 lines (see
[How much data and time](guidance/how-much-data.md)).

## Next steps

- `--xml` fills in the lines of an eScriptorium export and keeps its IDs and layout, so
  the text can be imported back.
- Corrected pages become training data; keep a fixed `test/` folder to measure each round.
- Correct to the same rules as your training data.

Then go on to:

- [Choose your transcription conventions](guidance/conventions.md).
- [Transcribe a whole collection](whole-collection.md), when the model is good enough to
  use without correcting every page.
