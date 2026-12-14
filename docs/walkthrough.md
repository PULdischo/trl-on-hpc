---
use_cases: [M1, M2, N3]
---

# Walkthrough: a transcription model from eScriptorium or CHURRO

This walkthrough follows one example from start to finish. Say you transcribe
16th–17th-century Spanish letters in [eScriptorium](https://escriptorium.inria.fr) and want
a model that reads them. Replace the language and period with your own.

In this walkthrough, you will:

- export your transcriptions and copy them to the cluster,
- check what the training data looks like before you spend GPU time,
- score a model before training, train it, and score it again on the same test pages,
- add public training data from CHURRO-DS if you have few transcriptions.

## Prerequisites

- You have finished [Getting started](getting-started.md): the software is installed and
  the 10-minute test ran.
- You have some transcribed pages, or a collection that
  [CHURRO-DS covers](guidance/languages.md).
- Before you transcribe hundreds of pages, read [Which model?](guidance/choosing-a-model.md):
  a specialist model (CHURRO-3B) or a commercial API may already read your material well
  enough.

## Choose a route

There are three routes, depending on what you have:

| Route | You have | The model trains on | Best when |
|---|---|---|---|
| [A](#route-a-your-escriptorium-transcriptions) | pages transcribed in eScriptorium (or Transkribus) | your own lines or pages | you have at least about 10 checked pages (about 250 lines) |
| [B](#route-b-no-transcriptions-yet-start-from-churro-ds) | few or no transcriptions | pages from CHURRO-DS | CHURRO-DS covers your language, period and script |
| [C](#route-c-both-measured-on-your-own-pages) | some transcribed pages | your pages and CHURRO-DS pages | you want more training data than you have transcribed |

Every route scores the model *before* and *after* training on the same test pages, so you
can tell whether training helped. The example configs fine-tune **Qwen3-VL-8B**.
[How much data and time](guidance/how-much-data.md) tells you what results to expect.

## Route A: your eScriptorium transcriptions

### Step 1: Export your pages

In eScriptorium, open the document and select only the pages whose transcription you have
checked: half-finished pages teach the model mistakes. Click *Export*, choose **ALTO** (or
PAGE), choose which transcription to export if the document has several, and tick
**Include images**. From Transkribus, export PAGE XML with images.

### Step 2: Copy the export to the cluster

Upload the zip file with the *Files* app on [mydella](https://mydella.princeton.edu) or
[myadroit](https://myadroit.princeton.edu), or run this on your own computer:

```bash
scp export_doc12_letters_alto.zip <YourNetID>@della.princeton.edu:/scratch/gpfs/<PI>/<YourFolder>/trl-on-hpc/data/
```

Then unzip it on the cluster:

```bash
cd /scratch/gpfs/<PI>/<YourFolder>/trl-on-hpc
unzip data/export_doc12_letters_alto.zip -d data/letters
```

Each page is now one XML file next to its image. Several documents can go in
subfolders of `data/letters`.

### Step 3: Decide between lines and pages

The model can learn from single lines cut out of each page (`unit: line`), or from whole
pages (`unit: page`). Lines are usually the better choice:

| | `unit: line` | `unit: page` |
|---|---|---|
| Accuracy per transcribed page | **higher:** 1,000 lines (about 35 pages) gave a median CER of 10.5% on medieval manuscripts | lower: 1,000 handwritten pages gave 24% |
| Training time, Qwen3-VL-8B on one A100 | about 0.2 s per line per epoch | about 2 s per page per epoch |
| Using the model on new documents | the pages must be segmented into lines first | reads whole page images directly (`--images`) |

CER is the character error rate: 0.10 means one character in ten is wrong. The accuracy
figures come from our [learning curves](guidance/how-much-data.md), measured with
Qwen2.5-VL-3B; Qwen3-VL-8B ends up at about the same place after training.

Start with lines if you have them. `configs/escriptorium_lines.yaml` is set up for lines.
For pages, change `unit: line` to `unit: page`, and copy the `training` and `predict`
settings from `configs/escriptorium_plus_churro.yaml`.

### Step 4: Make a config and check what it reads

Copy the example config and point it at your data. Open `configs/letters.yaml` in an
editor and set `data.path: data/letters` and `training.output_dir: outputs/letters`.
Then run `data.py`, which reads the data the way training will, on the login node,
without a GPU:

```bash
cp configs/escriptorium_lines.yaml configs/letters.yaml
python data.py configs/letters.yaml
```

For an export of 64 pages, it prints something like this:

```text
Read 64 pages. Examples (lines): train=1690 from 55 pages, eval=58 from 3 pages, test=176 from 6 pages
--- train example 0: checks/preview/letters/train_0.jpg
prompt:   Transcribe this line of text exactly as written.
response: muy magnifico señor
```

Check three things:

1. **Are the page and line counts what you expect?** If you see a `Skipped N XML file(s)`
   warning, see [Troubleshooting](reference/troubleshooting.md).
2. **Do the images in `checks/preview/letters/` show whole lines,** with the neighboring
   lines whited out?
3. **Is the text the transcription you meant to export?** To leave out marginalia,
   headings or other kinds of region, use `include_types` or `exclude_types`
   ([Data formats](data.md#transcriptions-from-escriptorium-transkribus-or-htr-united)).

The data is split by page: 10% of pages for testing, and 5% for watching training.
Splitting by page, rather than by line, keeps the test fair: the model never sees other
lines of a test page during training.

### Step 5: Score the model before training

Download the model on the login node, then submit a prediction job without an adapter,
so that you have a baseline:

```bash
python fetch.py config configs/letters.yaml
sbatch predict.slurm configs/letters.yaml --no-adapter
```

The end of the job's log, `logs/trl-predict-<jobid>.out`, shows the scores on your test
lines, for example `cer 0.53` for an untrained model. Every transcription is saved in
`predictions/letters__base__test.jsonl`.

### Step 6: Train

Estimate the training time from your number of training lines: lines × 3 epochs × 0.2 s.
For 1,690 lines that is about 17 minutes, plus a few minutes to load the model. Ask for
about 1.5 times your estimate, rounded up:

```bash
sbatch --time=01:00:00 train.slurm configs/letters.yaml
```

Follow the log with `tail -f logs/trl-train-<jobid>.out`. The loss should fall quickly in
the first few hundred steps. When the job ends, the adapter is in `outputs/letters/final`.

/// note | Large scans train more slowly
Line images are cut from the page scan. Scans 4,000 px wide or more can make training
several times slower. Set `max_image_size: 1536` at the top of `data:` to shrink them.
///

### Step 7: Score the trained model

Run the same prediction job, now with the adapter:

```bash
sbatch predict.slurm configs/letters.yaml --adapter outputs/letters/final
```

Compare the two CERs. With about 1,700 lines, expect something like the medieval
manuscripts in [How much data and time](guidance/how-much-data.md): from about 0.5
untrained to about 0.12. To find the lines where the model is still wrong, sort
`predictions/letters__letters__test.jsonl` by `cer`.

If the result isn't good enough, transcribe more pages (results kept improving up to
10,000 lines in our tests), or add related data from HTR-United or CHURRO-DS
([Route C](#route-c-both-measured-on-your-own-pages)).

### Step 8: Use the model

See [Use the fine-tuned model](using-models.md). A page-level model transcribes a folder
of page images with `--images`. A line-level model reads line images, so new documents
must first be segmented into lines, for example in eScriptorium. `--xml` then fills in
the text of every line of an ALTO or PAGE export, ready to import back into eScriptorium:
see [Correct in eScriptorium and train again](escriptorium.md). For thousands of pages,
see [Transcribe a whole collection](whole-collection.md).

## Route B: no transcriptions yet, start from CHURRO-DS

[CHURRO-DS](https://huggingface.co/datasets/stanford-oval/churro-dataset) has about 100,000
transcribed historical pages (for research use only). Find the part that matches your
documents:

```bash
python find_data.py --language Spanish --from 1500 --to 1700 --type handwriting
```

This lists the matching collections with their estimated dates, page counts and licenses,
and matching HTR-United datasets. See
[Data formats](data.md#find-more-training-data-churro-ds-and-htr-united) for all the
options.

### Step 1: Try CHURRO-3B first

If CHURRO-DS covers your material, a model has already been trained on it:
[`stanford-oval/churro-3B`](https://huggingface.co/stanford-oval/churro-3B). In our tests
it read Spanish handwriting better than Qwen2.5-VL-3B fine-tuned on 1,000 CHURRO pages
([How much data and time](guidance/how-much-data.md)). Run it on a folder of your page
images:

```bash
python fetch.py config configs/churro3b_my_pages.yaml
sbatch predict.slurm configs/churro3b_my_pages.yaml --no-adapter --images data/my_page_images/
```

It writes a `.md` transcription next to each image. If those are good enough, you are
done. If not, correct its output for a few dozen of your own pages, so that you have
transcriptions of your own, and go to Route A or C.

### Step 2: Or train your own model on CHURRO-DS

To train a different or larger model, or on a narrower period, write a config that
downloads only the matching files (here 7 of CHURRO's 107), then score, train and score
again:

```bash
python find_data.py --language Spanish --from 1500 --to 1700 --type handwriting \
    --write-config configs/spanish_handwriting_1500_1700.yaml
python fetch.py config configs/spanish_handwriting_1500_1700.yaml
sbatch predict.slurm configs/spanish_handwriting_1500_1700.yaml --no-adapter
sbatch train.slurm   configs/spanish_handwriting_1500_1700.yaml
sbatch predict.slurm configs/spanish_handwriting_1500_1700.yaml --adapter outputs/spanish_handwriting_1500_1700/final
```

/// warning | This tests on CHURRO's pages, not yours
Here the test pages come from CHURRO-DS itself. That tells you how well the model reads
CHURRO's documents, not yours. Test on your own pages as soon as you have some
([Route C](#route-c-both-measured-on-your-own-pages)).
///

## Route C: both, measured on your own pages

CHURRO-DS gives you hundreds or thousands of related pages. Your own pages teach the model
your hand and conventions, and they are the only fair test.
`configs/escriptorium_plus_churro.yaml` combines the two:

- **your export** (`data/my_export`, whole pages): 70% for training, 10% to watch
  training, and **20% for the test**;
- **1,000 random CHURRO pages** of Spanish handwriting, for training only.

CHURRO-DS has whole pages only, so this route uses `unit: page`.

### Step 1: Make the config

Copy the example config. In the copy, change the XML source's `path` to `data/letters`
and `training.output_dir` to `outputs/letters_churro`. For a language other than Spanish,
replace the CHURRO source's `data_files` and filters with the ones that
`find_data.py --language <yours> --from <year> --to <year> --write-config ...` writes.
Then check the data and download everything:

```bash
cp configs/escriptorium_plus_churro.yaml configs/letters_churro.yaml
python data.py configs/letters_churro.yaml          # check: the test pages must all be yours
python fetch.py config configs/letters_churro.yaml
```

### Step 2: Get three scores on the same test pages

Score the untrained general model, the untrained specialist, and the general model after
training:

```bash
sbatch predict.slurm configs/letters_churro.yaml --no-adapter                # 1. Qwen, untrained
sed 's|data/my_export|data/letters|' configs/churro3b_my_pages.yaml > configs/letters_churro3b.yaml
python fetch.py config configs/letters_churro3b.yaml
sbatch predict.slurm configs/letters_churro3b.yaml --no-adapter              # 2. CHURRO-3B, untrained
sbatch --time=04:00:00 train.slurm configs/letters_churro.yaml               #    about 2 h for 1,200 pages
sbatch predict.slurm configs/letters_churro.yaml --adapter outputs/letters_churro/final   # 3. trained
```

`letters_churro3b.yaml` uses the same split settings as `letters_churro.yaml`, so its test
pages are the same. Keep whichever model does best on your pages. To see how much the
CHURRO pages help, train once more with the CHURRO source removed and compare.

## Summary

- Score before and after training, on the same test pages, split by page or document.
- Train on lines if your pages are segmented: it needs far fewer transcribed pages.
- If CHURRO-DS covers your material, try CHURRO-3B before training anything.
- Public data helps most when you have few pages of your own, but only your own pages
  tell you how well the model reads your collection.

## Next steps

- [Use the fine-tuned model](using-models.md) on new pages, or share it on the Hugging
  Face Hub.
- [Data formats and options](data.md) lists every data setting.
- The [case studies](case-studies/index.md) show these routes on real collections.
