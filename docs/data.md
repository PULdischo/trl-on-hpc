---
use_cases: [M1, N3, N4, N5]
---

# Data formats and options

This page is the reference for every kind of training data this repository reads,
including the eScriptorium exports that [the walkthrough](walkthrough.md) uses.

On this page:

- [Choose a data layout](#choose-a-data-layout): image and text pairs, `metadata.jsonl`,
  ALTO or PAGE XML, or a dataset on the Hugging Face Hub
- [Transcriptions from eScriptorium, Transkribus or HTR-United](#transcriptions-from-escriptorium-transkribus-or-htr-united)
- [Find more training data](#find-more-training-data-churro-ds-and-htr-united) in CHURRO-DS and HTR-United
- [Combine sources](#combine-sources), including ones with different transcription conventions
- [Check your training data](#check-your-training-data-optional) for bad pages

Put your data under `data/`. Git ignores this folder, so your images and transcriptions
are never committed by accident.

## Choose a data layout

### Image and text file pairs

This is the format vlms-on-hpc writes, so you can run a model there, correct its
transcriptions by hand, and fine-tune on the corrected text here.

```text
data/my_letters/
├── 0001.jpg
├── 0001.md        <- the correct transcription / answer for 0001.jpg
├── 0002.jpg
├── 0002.md
└── ...
```

Every image gets the same prompt, which you set with `data.prompt` in the config.

### A `metadata.jsonl` file

Use this layout when each image has its own question, or when you want to choose the
splits yourself:

```jsonl
{"file_name": "0001.jpg", "prompt": "Who signed this letter?", "response": "Maria Ruiz", "split": "train"}
{"file_name": "0002.jpg", "prompt": "What year is this map?",  "response": "1784",       "split": "test"}
```

`split` is optional. If you leave it out, 10% of the examples go to `eval` and 10% go to
`test` at random.

For either folder layout, copy `configs/htr_folder_example.yaml`, point `data.path` at your
folder, and follow [Route A](walkthrough.md#step-4-make-a-config-and-check-what-it-reads)
from step 4. `fetch.py config` then downloads only the model, because the data is already
on disk.

### ALTO or PAGE XML

Exports from eScriptorium and Transkribus, and most HTR-United datasets, are XML files next
to their images. See [the next section](#transcriptions-from-escriptorium-transkribus-or-htr-united).

### A dataset on the Hugging Face Hub

Set `source: hub`, `name:`, the split
names, and which columns hold the image, the prompt, and the answer.
`configs/chartqa_qwen2vl_7b.yaml` is an example for a task other than transcription.
It reproduces the TRL cookbook
[Fine-Tuning a VLM with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl):
Qwen2-VL-7B answering questions about charts (ChartQA), with QLoRA (4-bit) and LoRA
rank 8. It needs an 80 GB GPU (`--constraint=gpu80`) and about 6 hours. For question
answering, `predict.py` also reports `exact_match`, and `relaxed_match` (numbers within
5%, the usual ChartQA metric).

## Transcriptions from eScriptorium, Transkribus or HTR-United

[Route A](walkthrough.md#route-a-your-escriptorium-transcriptions) of the walkthrough shows
how to export from eScriptorium or Transkribus and train on the export. Each XML file
describes one page: where each text region and line is on the image, and its
transcription. ALTO and PAGE are both detected automatically. Choose what the model sees
with `data.unit`:

| `unit` | One training example is... | Good for |
|---|---|---|
| `line` | one line, cropped from the page → its text | classic HTR. You get many small examples, which train fast and need little memory |
| `region` | one text region (a column, a marginal note) → its lines | keeping some layout context |
| `page` | the whole page → all its text, line by line | transcribing whole pages in one go, as vlms-on-hpc does. Needs more GPU memory |

`configs/escriptorium_lines.yaml` is the line-level starting point for your own export.
`configs/htr_alto_lines.yaml` trains on an HTR-United dataset (CREMMA Medieval). Other useful options:

- **`include_types` / `exclude_types`** choose which regions to use by their
  type: [SegmOnto](https://segmonto.github.io) names such as `MainZone`,
  `MarginTextZone` or `DropCapitalZone` in eScriptorium, or PAGE types such as
  `paragraph`. `MainZone` also matches `MainZone#1`.
- **Splits are made by page**, so lines from one page never end up in both
  training and test. To choose the splits yourself, put the files in folders
  named `train/`, `val/` and `test/`.
- **`image_path`**, if the images are in a different folder from the XML. Images
  are matched by the file name written in the XML.
- **Line crops are masked**: a line's rectangle usually catches parts of the lines
  above and below, so everything outside the line's outline (its polygon in the XML)
  is whited out. Without this, an untrained model often transcribes the wrong line.
  Turn it off with `mask_lines: false`.
- Coordinates are rescaled automatically if your images are a different size from
  the ones you transcribed on.

### Shared datasets from HTR-United

 [HTR-United](https://htr-united.github.io)
catalogs over 130 openly licensed ground-truth datasets in ALTO or PAGE XML.
They cover many languages, scripts and periods. Search it from the login node:

```bash
python fetch.py htr-united --language fra --format alto     # or: lat, deu, eng, spa, ...
python fetch.py htr-united "notarial" --script Latn
```

Each result shows how to download it. Datasets on GitHub are cloned with `git
clone`. Datasets on Zenodo are downloaded with:

```bash
python fetch.py zenodo 10.5281/zenodo.13757440 data/transcriboquest
```

You can mix your own export with a related HTR-United dataset by putting both
under one folder. Always check the dataset's license.

Use `predict.py` to compare the **character error rate (CER)** before and after
fine-tuning. It is the standard metric for handwritten text recognition: 0.05 means 5
wrong characters in 100, and lower is better.

## Find more training data: CHURRO-DS and HTR-United

If you don't have enough transcriptions of your own, other people's may help,
especially from the same script, period and kind of document. `find_data.py`
searches two collections:

- **[CHURRO-DS](https://huggingface.co/datasets/stanford-oval/churro-dataset)**:
  about 100,000 page images with transcriptions, from 155 collections in 46
  languages, spanning 22 centuries. Handwriting and print. **Research use only.**
- **[HTR-United](https://htr-united.github.io)**: about 140 ALTO / PAGE XML
  datasets, each with its own license (usually CC-BY or CC-BY-SA).

```bash
python find_data.py --language Spanish --from 1500 --to 1700 --type handwriting
python find_data.py --language Latin --century 12 --script Latin
python find_data.py --language fra --search notarial      # names or ISO 639-3 codes
```

Languages can be English names or ISO 639-3 codes. Historical varieties are
included automatically: `French` also finds Middle French (`frm`) and Old French
(`fro`). CHURRO has no date column, so its dates are *estimated* from each
page's description. That works for about a third of the pages, so treat CHURRO
date ranges as approximate.

The first run builds a small index of CHURRO (`data/catalogs/churro_index.parquet`,
about a minute). It reads only the metadata, not the images. So `find_data.py` knows
which of CHURRO's 107 data files hold the pages you want. Add
`--write-config configs/my_run.yaml` to get a training config that downloads only
those files (often a few GB instead of 139 GB) and keeps only the matching
collections. Matching HTR-United datasets are listed at the bottom of the config,
ready to add once you've downloaded them.

```bash
python find_data.py --language Spanish --from 1500 --to 1700 --type handwriting \
    --write-config configs/spanish_handwriting_1500_1700.yaml
python fetch.py config configs/spanish_handwriting_1500_1700.yaml     # downloads 7 of 107 files
```

CHURRO's transcriptions are XML in its own `<HistoricalDocument>` format. By
default they are turned into plain text, one line per line (`churro_output: text`).
To train a model that writes CHURRO's XML, set `churro_output: xml`.

**With Claude Code:** this repo includes a `find-training-data` skill. Ask
Claude, for example, *"what training data is there for 17th-century Dutch
handwriting?"*. It runs the search, explains what fits, and can write the config.

## Combine sources

Put several sources under `data.sources`. Each one keeps its own settings (path, unit,
prompt, filters), and settings outside the list apply to all of them:

```yaml
data:
  sources:
    - source: hub                       # a CHURRO subset (written by find_data.py)
      name: stanford-oval/churro-dataset
      data_files: {train: [data/train-00030-of-00101.parquet], test: [data/test-00000-of-00003.parquet]}
      train_split: train
      test_split: test
      response_column: cleaned_transcription
      filters: [{dataset_id: codea, document_type: handwriting}]
    - source: xml                       # your own eScriptorium export
      path: data/my_letters
      unit: page
      test_fraction: 0.2                # keep your own pages for the test
  prompt: Transcribe all the text on this page, line by line.
  max_image_size: 1536
```

The model then trains on all of them together. Use `max_train_samples` inside a source to
cap how much it contributes.

/// warning | Three settings work only at the top of `data:`
`max_image_size`, `system_prompt` and `churro_output` apply to all sources at once. Set
inside one source, they are ignored, and `data.py` prints a warning. In one of our runs
this left 8,800-px scans unresized, and training ran 8 times slower.
///

### Sources with different transcription conventions

 If one source writes letter
forms (ſ, ꞇ, ı) where yours writes plain letters (s, t, i), the model learns both and
is scored wrong on every one. Map them while loading, in that source's settings
(XML sources):

```yaml
    char_map: {"ı": "i", "ꞇ": "t", "ſ": "s", "ꝩ": "v", "ꝺ": "d"}
```

To find such differences, compare how often each character occurs in the two sources.

### Ground truth whose images are on handrit.is

 Some published Old Norse–Icelandic
ground truth (e.g. [OICEN-HTR](https://zenodo.org/records/15389282)) ships without
images. `handrit.py` lists a manuscript's images from its catalog record, downloads them (one
per second, to be gentle on the server) under the names the XML expects, and checks that
each image has the size the line coordinates assume. If the transcriptions and the images
are numbered differently, `python handrit.py align` matches them by content.

/// warning | No reuse license
handrit.is publishes no reuse license for its images. Check the terms for your use first,
keep the images on the cluster, and don't redistribute them.
///

```bash
python handrit.py images "AM 519 a 4to"
python handrit.py fetch "AM 519 a 4to" data/oicen/gt/AlexS --name "AlexS-{n:03d}.jpg"
python handrit.py check data/oicen/gt/AlexS
```

If `check` reports a mismatch, the ground truth was made on a different crop or scan,
and its line coordinates will not fit the downloaded image.

## Check your training data (optional)

Exports often contain pages that will teach the model the wrong thing: pages that
were only partly transcribed, blank pages, or an image paired with the wrong XML.
`verify.py data` looks at every page next to its transcription with
[ocr-decision-0.8b](https://huggingface.co/davanstrien/ocr-decision-0.8b), a small
model (0.8B) that answers yes/no questions about a page and a text without
generating anything. It flags pages where the transcription is missing a block of
text (`omission`), contains text not on the page (`extra`), or where there is no
text at all (`blank`):

```bash
python fetch.py model davanstrien/ocr-decision-0.8b          # login node, once
sbatch --qos=gpu-test verify.slurm data configs/my.yaml --split train
```

It writes a score for every page to `checks/<config>__train.jsonl` and the flagged
ids to `checks/<config>__train__exclude.txt`. **Look at a few flagged pages
before removing anything:** the checker has seen little handwriting, and its
`omission` check is the least reliable.
To leave the pages out, add `exclude: checks/<config>__train__exclude.txt` to the
data section (or to one source). The list is recorded in `training_data.json`.
It checks pages and regions, not single lines.

/// warning | Look for invisible characters too
The checker compares the text with the image, so it cannot see characters that are not
printed. Transcriptions typed into web forms or word processors often carry runs of
non-breaking spaces (U+00A0), zero-width spaces or tabs. A model learns to write them, and
in our [GAM case study](case-studies/gam.md#what-went-wrong-first-invisible-text-in-the-training-data)
it then ran to the token limit on up to 1 page in 8. Replace them before training, for
example with `text.replace("\xa0", " ").replace("\u200b", "")`, and collapse long runs of
spaces and blank lines.
///

## Next steps

- [How much data and time](guidance/how-much-data.md) gives measured learning curves, so
  you can plan how much to transcribe.
- [The config file](reference/config.md) lists every setting.
- Whatever data you use, always compare against the `--no-adapter` baseline.
