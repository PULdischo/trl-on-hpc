# 5. Data formats and options

This page is the reference for everything [the walkthrough](walkthrough.md)
uses, and for other kinds of data. Put your data under `data/` (this folder is
ignored by git). There are four layouts: image + text pairs, `metadata.jsonl`, ALTO / PAGE XML (see
[below](#transcriptions-from-escriptorium-transkribus-or-htr-united)), and datasets on the Hugging Face Hub.

**A. Image + text file pairs.** This is the format vlms-on-hpc writes, so you can
run a model there, correct its transcriptions by hand, and fine-tune on the
corrected text here.

```
data/my_letters/
├── 0001.jpg
├── 0001.md        <- the correct transcription / answer for 0001.jpg
├── 0002.jpg
├── 0002.md
└── ...
```

Every image gets the same prompt, which you set with `data.prompt` in the config.

**B. A `metadata.jsonl` file**, when each image has its own question or you want
to choose the splits yourself:

```jsonl
{"file_name": "0001.jpg", "prompt": "Who signed this letter?", "response": "Maria Ruiz", "split": "train"}
{"file_name": "0002.jpg", "prompt": "What year is this map?",  "response": "1784",       "split": "test"}
```

`split` is optional. If you leave it out, 10% of the examples go to `eval` and
10% go to `test` at random.

Then copy `configs/htr_folder_example.yaml`, point `data.path` at your folder,
and follow the steps of [Route A](walkthrough.md#route-a-your-escriptorium-transcriptions) from step 4.
`fetch.py config` only downloads the model, because the data is already on disk.

**C. A dataset on the Hugging Face Hub.** Set `source: hub`, `name:`, the split
names, and which columns hold the image, the prompt, and the answer.
`configs/chartqa_qwen2vl_7b.yaml` is an example for a task other than transcription.
It reproduces the TRL cookbook
[Fine-Tuning a VLM with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl):
Qwen2-VL-7B answering questions about charts (ChartQA), with QLoRA (4-bit) and LoRA
rank 8. It needs an 80 GB GPU (`--constraint=gpu80`) and about 6 hours. For question
answering, `predict.py` also reports `exact_match`, and `relaxed_match` (numbers within
5%, the usual ChartQA metric).

## Transcriptions from eScriptorium, Transkribus, or HTR-United

How to export from eScriptorium or Transkribus and train on the export is in
[Route A](walkthrough.md#route-a-your-escriptorium-transcriptions). Each XML file describes one page: where each text region and line is on the
image, and its transcription. Both formats are detected automatically. Choose
what the model sees with `data.unit`:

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

**Shared datasets from HTR-United.** [HTR-United](https://htr-united.github.io)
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

Use `predict.py` to compare **character error rate (CER)** before and after
fine-tuning. It is the standard HTR metric: 0.05 means 5 wrong characters in 100.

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

## Combining sources

Put several sources under `data.sources`. Each one keeps its own settings (path,
unit, prompt, filters), and settings outside the list apply to all of them:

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

The model then trains on all of them together. Use `max_train_samples` inside a
source to cap how much it contributes.

**Sources with different transcription conventions.** If one source writes letter
forms (ſ, ꞇ, ı) where yours writes plain letters (s, t, i), the model learns both and
is scored wrong on every one. Map them while loading, in that source's settings
(XML sources):

```yaml
    char_map: {"ı": "i", "ꞇ": "t", "ſ": "s", "ꝩ": "v", "ꝺ": "d"}
```

To find such differences, compare how often each character occurs in the two sources.

**Ground truth whose images are on handrit.is.** Some published Old Norse–Icelandic
ground truth (e.g. [OICEN-HTR](https://zenodo.org/records/15389282)) ships without
images. `handrit.py` lists a manuscript's images from its catalogue record, downloads
them (one per second) under the names the XML expects, and checks that each image
has the size the line coordinates assume. handrit.is publishes no reuse licence:
check the terms for your use first, and do not redistribute the images.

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
`omission` check is the least reliable (see the [usage notes](guidance/how-much-data.md)).
To leave the pages out, add `exclude: checks/<config>__train__exclude.txt` to the
data section (or to one source). The list is recorded in `training_data.json`.
It checks pages and regions, not single lines.

**How much data do I need?** See [Usage: how much data and time](guidance/how-much-data.md)
for measured learning curves. Always compare against the `--no-adapter` baseline.
