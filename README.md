# TRL on HPC

Fine-tune an open vision-language model (VLM) on your own images on Princeton's
research computing clusters (Adroit, Della).

This repo is the training companion to
[vlms-on-hpc](https://github.com/PULdischo/vlms-on-hpc). That repo *uses* a
model to read images. This one *teaches* a model to do your task better, such as
reading a particular hand, answering questions about charts, or describing
objects in your field's vocabulary. It turns the Hugging Face cookbook
[Fine-Tuning a Vision Language Model with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl)
into scripts that run as Slurm jobs.

What you get:

- **LoRA / QLoRA fine-tuning** of any Hugging Face image-text-to-text model
  (Qwen2/2.5/3-VL, Gemma 3, SmolVLM, LLaVA, ...) with
  [TRL](https://huggingface.co/docs/trl)'s `SFTTrainer`.
- **Your data, three ways:** a dataset on the Hugging Face Hub, a folder of
  images with transcriptions or answers next to them, or **ALTO / PAGE XML**
  exported from eScriptorium or Transkribus, or downloaded from
  [HTR-United](https://htr-united.github.io). Several sources can be combined in one run.
- **Find more training data** for a language, period or script in
  [CHURRO-DS](https://huggingface.co/datasets/stanford-oval/churro-dataset)
  (~100K historical pages) and HTR-United, and download only the part you need.
- **Before/after scores** (character error rate for transcription; exact match and
  relaxed accuracy for question answering), so you can tell whether fine-tuning helped.
- **Slurm scripts** that work offline on compute nodes, and use several GPUs
  when you request them.

You set up a run with one YAML file in `configs/`, so you don't have to edit Python.
New here? Set up (sections 1–3), then follow [section 4](#4-walkthrough-a-transcription-model-from-escriptorium-or-churro),
which trains a transcription model from an eScriptorium export, from CHURRO-DS, or from both.

## How it works

```
 login node (has internet)               compute node (GPU, no internet)
 ─────────────────────────               ────────────────────────────────
 bash setup.sh            (once)
 python fetch.py config <cfg>   ──►   sbatch predict.slurm <cfg> --no-adapter   # score the base model
                                       sbatch train.slurm   <cfg>                # fine-tune
                                       sbatch predict.slurm <cfg> --adapter ...  # score the fine-tuned model
 python fetch.py to-hub ...     ◄──   outputs/<run>/final  (your LoRA adapter)
```

## 1. Connect to the cluster

You need a Research Computing account:
[request access to Adroit](https://forms.rc.princeton.edu/registration/?q=adroit)
(open to anyone at Princeton for coursework and small projects), or ask your PI
about Della. Off campus, connect to the university VPN first.

- **In the browser:** go to [myadroit.princeton.edu](https://myadroit.princeton.edu)
  (or [mydella.princeton.edu](https://mydella.princeton.edu)) and choose
  *Clusters → Shell Access*.
- **With SSH:** `ssh <YourNetID>@adroit.princeton.edu` (or `della.princeton.edu`).

## 2. Set up (once)

Work in your scratch folder, because your home folder is too small for models.
On Adroit it is `/scratch/network/<YourNetID>`. On Della it is `/scratch/gpfs/<YourNetID>`.

```bash
cd /scratch/network/$USER          # Della: cd /scratch/gpfs/$USER
git clone https://github.com/PULdischo/trl-on-hpc.git
cd trl-on-hpc
bash setup.sh
source ~/.bashrc
conda activate trl
```

`setup.sh` moves the conda, pip and Hugging Face caches to scratch and creates a
conda environment called `trl` from `environment.yml`. This takes 10-15 minutes.
The first `import torch` from scratch can also take several minutes, because
GPFS is slow at reading many small files for the first time. Later runs are faster.

> Prefer [uv](https://docs.astral.sh/uv/)? Run `uv venv --python 3.12 .venv` and
> install the `pip:` packages listed in `environment.yml` into it. The Slurm
> scripts use `.venv` automatically when it exists.

> If `module load anaconda3/2026.7` fails, run `module avail anaconda3` and change
> the version in `setup.sh`, `train.slurm` and `predict.slurm` to one your cluster has.

## 3. Check that everything works (10 minutes)

Before you queue a long job, run the smoke test. It trains Qwen2-VL-2B for 10
steps on 64 ChartQA examples.

```bash
python fetch.py config configs/smoke_test.yaml     # login node: downloads model + data
sbatch train.slurm configs/smoke_test.yaml
```

On Della, use the `gpu-test` fast lane, where short test jobs usually start
within minutes:

```bash
sbatch --qos=gpu-test --time=00:30:00 train.slurm configs/smoke_test.yaml
```

Check on the job with `squeue --me`, and watch its log with
`tail -f logs/trl-train-<jobid>.out`. When it finishes, the log ends with
`Saved LoRA adapter to outputs/smoke_test/final`. Then:

```bash
sbatch predict.slurm configs/smoke_test.yaml --adapter outputs/smoke_test/final
```

After a job finishes, `jobstats <jobid>` shows how much of the GPU and memory it
actually used. Use that to size your next request.

### Choosing a GPU

| Cluster | Ask for | Gets you |
|---|---|---|
| Adroit | `--gres=gpu:1` | an A100 40 GB or 80 GB |
| Della | `--constraint=gpu80` | an A100 80 GB. Needed for 7B models |
| Della | `--constraint="gpu40&nomig"` | a whole A100 40 GB. Fine for 2-4B models |

On Della, a bare `--gres=gpu:1` may give you a *MIG slice*: one share of an
A100 that is split between users. That works for single-GPU jobs, but not for
multi-GPU training, so `job_env.sh` stops the job early if that happens. Don't set
`--partition` on Della: the scheduler picks one from your `--gres`, `--constraint`
and `--time`. Shorter `--time` requests start sooner, so ask for about 1.5× what
you expect the job to take.

## 4. Walkthrough: a transcription model from eScriptorium or CHURRO

This section follows one example from start to finish. Say you transcribe
16th–17th-century Spanish letters in [eScriptorium](https://escriptorium.inria.fr)
and want a model that reads them. Replace the language and period with your own.
There are three routes:

| Route | You have | The model trains on | Best when |
|---|---|---|---|
| [A](#route-a-your-escriptorium-transcriptions) | pages transcribed in eScriptorium (or Transkribus) | your own lines or pages | you have at least ~10 checked pages (≈ 250 lines) |
| [B](#route-b-no-transcriptions-yet-start-from-churro-ds) | few or no transcriptions | pages from CHURRO-DS | CHURRO-DS covers your language, period and script |
| [C](#route-c-both-measured-on-your-own-pages) | some transcribed pages | your pages + CHURRO-DS pages | you want more training data than you have transcribed |

Every route scores the model *before* and *after* training on the same test pages,
so you can tell whether training helped. The numbers in
[Usage](#usage-how-much-data-and-time) tell you what to expect.

### Route A: your eScriptorium transcriptions

**1. Export.** In eScriptorium, open the document and select the pages whose
transcription you have checked. Half-finished pages teach the model mistakes. Click
*Export*, choose **ALTO** (or PAGE), choose which transcription to export if
the document has several, and tick **Include images**. From Transkribus, export
PAGE XML with images.

**2. Copy it to the cluster** and unzip it under `data/`. Upload the zip with the
*Files* app on [mydella](https://mydella.princeton.edu) /
[myadroit](https://myadroit.princeton.edu), or from your computer:

```bash
scp export_doc12_letters_alto.zip <YourNetID>@della.princeton.edu:/scratch/gpfs/<YourNetID>/trl-on-hpc/data/
```

```bash
# on the cluster
cd /scratch/gpfs/$USER/trl-on-hpc
unzip data/export_doc12_letters_alto.zip -d data/letters
```

Each page is one XML file next to its image. Several documents can go in sub-folders
of `data/letters`.

**3. Lines or pages?** The model can learn from single lines cut out of the page,
or from whole pages:

| | `unit: line` | `unit: page` |
|---|---|---|
| Accuracy per transcribed page | **higher**: 1,000 lines (~35 pages) gave a median CER of 10.5% on medieval manuscripts | lower: 1,000 handwritten pages gave 24% |
| Training time | fast: ~0.26 s per line per epoch | ~1.8 s per page per epoch |
| Using the model on new documents | needs the pages segmented into lines first | reads whole page images directly (`--images`) |

Start with lines if you have them. `configs/escriptorium_lines.yaml` is set up for
lines, with the settings measured in [Usage](#usage-how-much-data-and-time). For
pages, change `unit: line` to `unit: page`, and copy the `training` and `predict`
settings from `configs/escriptorium_plus_churro.yaml`.

**4. Make a config and check what it reads.** This runs on the login node and uses no GPU:

```bash
cp configs/escriptorium_lines.yaml configs/letters.yaml
# edit configs/letters.yaml: data.path: data/letters, training.output_dir: outputs/letters
python data.py configs/letters.yaml
```

For an export of 64 pages, it prints something like:

```
Read 64 pages. Examples (lines): train=1690 from 55 pages, eval=58 from 3 pages, test=176 from 6 pages
--- train example 0: checks/preview/letters/train_0.jpg
prompt:   Transcribe this line of text exactly as written.
response: muy magnifico señor
```

Check three things. Are the page and line counts what you expect? If there is a
`Skipped N XML file(s)` warning, see [Troubleshooting](#troubleshooting). Do the saved
images in `checks/preview/letters/` show whole lines, with the neighbouring lines
whited out? Is the text the transcription you meant to export? To leave out
marginalia, headings or other kinds of region, use `include_types` /
`exclude_types` ([section 5](#transcriptions-from-escriptorium-transkribus-or-htr-united)).
The split is made by page: 10% of pages for testing, 5% for watching training.

**5. Download the model** (login node), **then score it before training**:

```bash
python fetch.py config configs/letters.yaml
sbatch predict.slurm configs/letters.yaml --no-adapter
```

The end of the job's log (`logs/trl-predict-<jobid>.out`) shows the scores on your
test lines, for example `cer 0.53` for an untrained model. Every transcription is
in `predictions/letters__base__test.jsonl`.

**6. Train.** Estimate the time from your number of training lines:
lines × 3 epochs × 0.26 s. For 1,690 lines that's about 22 minutes, plus a few minutes
to load. Ask for about 1.5× the estimate:

```bash
sbatch --time=01:00:00 train.slurm configs/letters.yaml
```

Watch the log with `tail -f logs/trl-train-<jobid>.out`. The loss should fall
quickly in the first few hundred steps. The adapter is saved to `outputs/letters/final`.

**7. Score it again** on the same test lines:

```bash
sbatch predict.slurm configs/letters.yaml --adapter outputs/letters/final
```

Compare the two CERs. With ~1,700 lines, expect something like the medieval
manuscripts in [Usage](#usage-how-much-data-and-time): from about 0.5 untrained to
about 0.12. To find the lines where the model is still wrong, sort
`predictions/letters__letters__test.jsonl` by `cer`. If the result isn't good
enough, transcribe more pages (the curves keep improving to 10,000 lines), or
add related data from HTR-United or CHURRO-DS (Route C).

**8. Use it.** See [section 6](#6-use-the-fine-tuned-model). A page-level model
transcribes a folder of page images with `--images`. A line-level model reads line
images, so new documents must first be segmented into lines, for example in
eScriptorium. Writing its transcriptions back into ALTO/PAGE for import into
eScriptorium is not supported yet.

### Route B: no transcriptions yet, start from CHURRO-DS

[CHURRO-DS](https://huggingface.co/datasets/stanford-oval/churro-dataset) has about
100,000 transcribed historical pages (research use only). Find the part that
matches your documents:

```bash
python find_data.py --language Spanish --from 1500 --to 1700 --type handwriting
```

It lists the matching collections, with their estimated dates, page counts and
licenses, and matching HTR-United datasets. See
[section 5](#find-more-training-data-churro-ds-and-htr-united) for all the options.

**First, try CHURRO-3B.** If CHURRO-DS covers your material, a model has already
been trained on it: [`stanford-oval/churro-3B`](https://huggingface.co/stanford-oval/churro-3B).
In our tests it read Spanish handwriting better than Qwen2.5-VL-3B fine-tuned on
1,000 CHURRO pages ([Usage](#usage-how-much-data-and-time)). Run it on a folder of
your page images:

```bash
python fetch.py config configs/churro3b_my_pages.yaml
sbatch predict.slurm configs/churro3b_my_pages.yaml --no-adapter --images data/my_page_images/
```

It writes a `.md` transcription next to each image. If those are good enough, you're
done. If not, correct its output for a few dozen of your own pages, so that you have
your own transcriptions, and go to Route A or C.

**To train your own model on CHURRO-DS instead**, for example a different or larger
base model, or a narrower period, write a config that downloads only the matching
files (here 7 of CHURRO's 107):

```bash
python find_data.py --language Spanish --from 1500 --to 1700 --type handwriting \
    --write-config configs/spanish_handwriting_1500_1700.yaml
python fetch.py config configs/spanish_handwriting_1500_1700.yaml
sbatch predict.slurm configs/spanish_handwriting_1500_1700.yaml --no-adapter
sbatch train.slurm   configs/spanish_handwriting_1500_1700.yaml
sbatch predict.slurm configs/spanish_handwriting_1500_1700.yaml --adapter outputs/spanish_handwriting_1500_1700/final
```

Here the test pages come from CHURRO-DS itself. That tells you how well the model
reads CHURRO's documents, not yours. Test on your own pages as soon as you have some (Route C).

### Route C: both, measured on your own pages

CHURRO-DS gives you hundreds or thousands of related pages. Your own pages teach
the model your hand and conventions, and they are the only fair test.
`configs/escriptorium_plus_churro.yaml` combines the two:

- **your export** (`data/my_export`, whole pages): 70% for training, 10% to watch
  training, and **20% for the test**;
- **1,000 random CHURRO pages** of Spanish handwriting, for training only.

CHURRO-DS has whole pages only, so this route works at `unit: page`.

```bash
cp configs/escriptorium_plus_churro.yaml configs/letters_churro.yaml
# edit: the xml source's path (data/letters), training.output_dir (outputs/letters_churro), and
# the CHURRO source: paste data_files and filters from
#   find_data.py --language <yours> --from <year> --to <year> --write-config ...
python data.py configs/letters_churro.yaml          # check: test pages must all be yours
python fetch.py config configs/letters_churro.yaml
```

Then three numbers, all on the same test pages:

```bash
sbatch predict.slurm configs/letters_churro.yaml --no-adapter                # 1. Qwen, untrained
sed 's|data/my_export|data/letters|' configs/churro3b_my_pages.yaml > configs/letters_churro3b.yaml
python fetch.py config configs/letters_churro3b.yaml
sbatch predict.slurm configs/letters_churro3b.yaml --no-adapter              # 2. CHURRO-3B, untrained
sbatch --time=04:00:00 train.slurm configs/letters_churro.yaml               #    ~2 h for 1,200 pages
sbatch predict.slurm configs/letters_churro.yaml --adapter outputs/letters_churro/final   # 3. trained
```

`letters_churro3b.yaml` uses the same split settings as `letters_churro.yaml`, so
its test pages are the same. Keep whichever model does best on your pages.
To see how much the CHURRO pages help, train once more with the CHURRO source
removed and compare.

## 5. Data formats and options

This section is the reference for everything [section 4](#4-walkthrough-a-transcription-model-from-escriptorium-or-churro)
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
and follow the steps of [Route A](#route-a-your-escriptorium-transcriptions) from step 4.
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

### Transcriptions from eScriptorium, Transkribus, or HTR-United

How to export from eScriptorium or Transkribus and train on the export is in
[Route A](#route-a-your-escriptorium-transcriptions). Each XML file describes one page: where each text region and line is on the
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

### Find more training data: CHURRO-DS and HTR-United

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

### Combining sources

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

### Check your training data (optional)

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
`omission` check is the least reliable (see the [usage notes](#usage-how-much-data-and-time)).
To leave the pages out, add `exclude: checks/<config>__train__exclude.txt` to the
data section (or to one source). The list is recorded in `training_data.json`.
It checks pages and regions, not single lines.

**How much data do I need?** See [Usage: how much data and time](#usage-how-much-data-and-time)
for measured learning curves. Always compare against the `--no-adapter` baseline.

## 6. Use the fine-tuned model

```bash
# Transcribe a folder of new images (writes 0001.md next to 0001.jpg, as in vlms-on-hpc)
sbatch predict.slurm configs/htr_folder_example.yaml --adapter outputs/htr_folder_example/final --images new_img/

# Merge the adapter into the base model, e.g. to serve it with vLLM in vlms-on-hpc
python merge.py outputs/htr_folder_example/final merged/my-htr-model

# Share it on the Hugging Face Hub (login node; private unless you add --public).
# Run `hf auth login` once first.
python fetch.py to-hub outputs/htr_folder_example/final <hf-username>/my-htr-adapter
```

The adapter in `outputs/<run>/final` is small (tens of MB). It only works together
with the base model named in its config.

### Check transcriptions without ground truth (optional)

On new images there is no reference to compute a CER against, but two kinds of
failure can still be found:

- **Loops and cut-offs.** Every answer that reaches `max_new_tokens` is marked in
  the predictions file, and its last 500 characters are compressed to tell the two
  apart ([method](https://danielvanstrien.xyz/posts/2026/ocr-loop-checks/)).
  A *loop* (`… BAD EMS BAD EMS BAD EMS`) compresses very well. To fix loops
  automatically, add `predict: {retry_loops: {no_repeat_ngram_size: 12}}` to the
  config: answers that end in a loop are generated again with that setting, and all
  other answers are left alone. (Setting it for every answer with `predict: {generate:
  ...}` also works for plain-text models, but it damages models that write XML, such
  as CHURRO-3B, whose tags legitimately repeat.) A *cut-off* page is just too long:
  raise `max_new_tokens`, or transcribe it by region (`unit: region`).
- **Hallucinated, missing or looping text.** Add `--verify` and each transcription
  is checked against its page image with ocr-decision-0.8b (as above). The flagged
  pages are listed, worst first, so you know which ones to review:

```bash
sbatch predict.slurm configs/my.yaml --adapter outputs/my/final --images new_img/ --verify
# or afterwards, on any predictions file:
sbatch --qos=gpu-test verify.slurm predictions predictions/my.jsonl --config configs/my.yaml
```

Scores are probabilities, but they are calibrated so that clear answers sit near
0.15 or 0.85, not 0 or 1. The default threshold is 0.5 (0.25 for `blank`, because
handwritten pages get lower "is there text?" scores); change it with
`verify: {threshold: 0.6}` (or per check: `{threshold: {omission: 0.6}}`). To pick a
threshold for your material, run `--verify` on your test split, where CER is known,
and `python verify.py report predictions/*.verify.jsonl` shows how well each check
separates good from bad pages and suggests a threshold.

How well it worked on the experiment's predictions ([Usage](#usage-how-much-data-and-time);
AUROC: 1.0 = perfect ranking, 0.5 = chance):

| | English print (720 pages) | Spanish handwriting (720 pages) |
|---|---|---|
| Finds repetition loops | 0.98 | 0.99 |
| Finds pages with CER > 0.2 (any check) | 0.98 | 0.79 |
| Best `loop` threshold | 0.75 | 0.25 |

It is reliable for loops, and for hallucinated or missing text on print. On
handwriting it is a rough guide. The best threshold also varies a lot between
collections, so calibrate on your own test pages. On the training data, it found
a CREMMA page whose transcription starts with a line that is not on the image.

### What is saved with the adapter

`outputs/<run>/final` also records what the model learned from, so you and others
can reproduce or audit it. It holds references only, never the images or text:

- `train_config.yaml`: the config you trained with.
- `training_data.json`: every data source, with the exact version used (Hugging
  Face commit, Git commit of an HTR-United clone, Zenodo DOI), its license and
  authors where known, the filters applied, and how many examples went into each split.
- `training_data.jsonl`: one line per example in train, eval and test, e.g.
  `{"split": "train", "source": 0, "example_id": "codea/1234"}` for CHURRO, or
  `{"split": "test", "source": 1, "file": "bnf_fr_1728/f10.xml", "box": [...]}` for a line from XML.
  Use it to check that no test page was trained on, or to compare two models fairly.
- `README.md` (the model card) gets a *Training data* table with links and licenses,
  so it is published along with the adapter by `fetch.py to-hub`.

Local data that isn't from a public source (your own export) is listed by its path
only. If your data is sensitive, check the file names before publishing.

## Usage: how much data and time

How many transcribed pages does fine-tuning need, how long does it take, and how
much better does the model get? We measured it for three kinds of material. We trained
Qwen2.5-VL-3B on growing random subsets of training data and scored every run on the
same held-out test pages. Those pages were never trained on.

| Experiment | Training data | Test set |
|---|---|---|
| **Spanish handwriting**, whole pages | CHURRO-DS (CODEA, ALDICAM, notarial records, ...) | 60 CHURRO dev/test pages |
| **English print**, whole pages (books, newspapers) | CHURRO-DS | 60 CHURRO dev/test pages |
| **Medieval French manuscripts**, single lines | CREMMA Medieval (HTR-United, ALTO) | 836 lines from held-out pages |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/learning_curves_dark.png">
  <img alt="Median character error rate against the number of training pages or lines, for Spanish handwriting, English print and medieval French lines. Every curve falls as data grows; lines fall fastest." src="docs/learning_curves.png">
</picture>

### Rules of thumb

| Your material | Untuned model | After fine-tuning (median CER) | Training time, 1 A100 |
|---|---|---|---|
| Printed pages | already good: 4% | 50 pages: 2.8% · 250: 1.5% · 500: 1.1%, then flat | 5–45 min |
| Handwritten pages | poor: 49% | 100 pages: 35% · 250: 27% · 1,000: 24% | 10–90 min |
| Manuscript **lines** (ALTO/PAGE) | poor: 31% | 250 lines: 16% · 1,000: 10.5% · 5,000: 6% · 10,000: 4% | 3–155 min |

CER = character error rate: 0.05 means 5 wrong characters in 100. The table gives the
median page (or line). The full results are in `experiments/results.csv`.

What this means in practice:

1. **Transcribe and train on lines if you can.** In eScriptorium or Transkribus the
   lines are already segmented. 1,000 lines (about 35 pages) gave a median CER of
   10.5% on medieval manuscripts. On Spanish handwriting, 1,000 whole pages gave 24%.
   These are different collections, so this is not a controlled comparison, but
   the gap is large. Line-level training gives the model one small, clear task per example.
2. **Check for a specialist model first.** If your language and period are in
   CHURRO-DS, `stanford-oval/churro-3B` starts at a median CER of 17% on Spanish
   handwriting. That is better than Qwen2.5-VL-3B fine-tuned on 1,000 pages. Fine-tuning
   CHURRO-3B on 100 more pages of the same kind of material did not improve it. Use
   your own pages to adapt it to a hand or collection that CHURRO doesn't cover.
3. **Print needs little data.** A general model already reads clean print well. About
   250 pages takes most of what fine-tuning can add (spelling conventions, long s, layout).
4. **More data keeps helping for handwriting and lines.** Nothing levelled off by
   1,000 pages or 10,000 lines. Each doubling of the data cut the line error rate by
   about a fifth (corpus CER 0.20 → 0.16 → 0.13 → 0.10 → 0.08 at 250, 500, 1,000, 2,500, 5,000
   lines, and 0.065 at 10,000).
5. **Random variation is small.** Three different random subsets of the same size
   differed by less than 0.01 CER for lines, and by up to 0.07 (median) for 50
   handwritten pages. Differences larger than that are real.
6. **Use `retry_loops`.** Whole-page models sometimes repeat a phrase until they run out
   of tokens. This happened on about 1 in 5 Spanish pages, both before and after
   fine-tuning, and on about 1 in 8 English pages. It hardly moves the median, but it
   ruins those pages. `predict: {retry_loops: {no_repeat_ngram_size: 12}}` halved the loops
   for fine-tuned Qwen models, and cut CHURRO-3B's from 5 to 0 (untuned) and 6 to 1 (fine-tuned).
   CHURRO-3B's corpus CER fell from 0.38 to 0.27, with the median unchanged (see [Check transcriptions without ground truth](#check-transcriptions-without-ground-truth-optional)).

### Time and GPU

| | Whole pages | Lines |
|---|---|---|
| Training, per example per epoch | ~1.8 s | ~0.26 s |
| 3 epochs on 1,000 examples | ~90 min | ~13 min |
| Transcribing, per example | 10–60 s (batch 4) | ~0.25 s (batch 32) |
| Peak GPU memory (LoRA, bf16) | 11–21 GB | 11–13 GB |

The memory figures mean that a 40 GB A100 is enough for 3B models. A 40 GB MIG
slice should also be enough for one-GPU jobs (not tested). Times are for Qwen2.5-VL-3B
with images of at most 1,536 px, LoRA r=16 and 3 epochs; larger models take longer. Page
transcription time depends on how much text is on the page: loops and long
newspaper pages take longest. The whole experiment (35 runs, plus the extra
decoding and checking runs) used about 29 A100-hours. To reproduce or extend
it, see `experiments/learning_curves.py`.

### Which languages have enough data?

Counts of openly available training pages in CHURRO-DS and HTR-United, from
`python find_data.py --overview`. HTR-United line counts are converted to pages at about 30
lines per page. *Amount* follows the curves above: **plenty** (1,000+ pages) is enough
for a solid handwriting model, and **good** (250+) covers most of the gain for print, or
a useful head start for handwriting. 29 more languages have less ("some" or "little").
Run `find_data.py --overview` for the full list, or use the `find-training-data` skill
to look for a specific period, script or kind of document.

| language | handwriting pages | print pages | HTR-United lines | period | amount |
|---|---|---|---|---|---|
| French | 18,299 | 25,709 | 858,058 | 8th-21st c. | plenty |
| German | 7,829 | 24,200 | 221,377 | 8th-20th c. | plenty |
| Dutch | 19,899 | 2,956 | 467,768 | 8th-20th c. | plenty |
| Latin | 11,340 | 6,534 | 225,226 | 8th-20th c. | plenty |
| Spanish | 5,745 | 8,649 | 46,432 | 10th-20th c. | plenty |
| English | 6,713 | 2,850 | 100,517 | 15th-20th c. | plenty |
| Chinese | 5,095 | 6 | 1,248 | 13th-20th c. | plenty |
| Czech | 122 | 3,129 | 1,314 | 15th-20th c. | plenty |
| Arabic | 2,922 | 0 | 13,974 | 12th-20th c. | plenty |
| Polish | 0 | 2,765 | 1,314 | 17th-20th c. | plenty |
| Japanese | 832 | 1,894 | 0 | 19th-19th c. | plenty |
| Slovenian | 0 | 2,663 | 0 | 19th-19th c. | plenty |
| Italian | 629 | 934 | 16,998 | 11th-20th c. | plenty |
| Greek | 685 | 137 | 11,568 | 9th-20th c. | good |
| Swedish | 499 | 210 | 213 | 10th-19th c. | good |
| Bulgarian | 0 | 677 | 0 | 19th-19th c. | good |
| Sanskrit | 122 | 531 | 1,444 | 19th-20th c. | good |
| Portuguese | 145 | 493 | 18,374 | 13th-20th c. | good |
| Khmer | 562 | 0 | 0 | ? | good |
| Norwegian | 381 | 0 | 0 | 20th-20th c. | good |
| Syriac | 362 | 0 | 20,705 | 11th-16th c. | good |
| Persian | 357 | 0 | 0 | ? | good |
| Vietnamese | 356 | 0 | 0 | 16th-16th c. | good |
| Hebrew | 297 | 44 | 13,782 | 10th-19th c. | good |
| Finnish | 45 | 223 | 0 | 19th-19th c. | good |

Historical varieties are counted under the modern language (Old French under French).
Periods are approximate. CHURRO-DS is for research use only; HTR-United datasets have
their own licenses. **Coptic, Icelandic and Old Norse** have no data in either catalog.

### Caveats

- One random subset per size above 100 examples. Repeated runs at 50–500 examples
  suggest the curves are stable, but single points can be off by a few points.
- One model (Qwen2.5-VL-3B), with the same settings at every size (LoRA r=16, learning
  rate 1e-4, 3 epochs), not tuned per size. Larger models and more epochs for small
  datasets may do better.
- CHURRO-3B was trained on CHURRO-DS's training split, which comes from the same
  collections as the test pages (but not the same pages). On a collection it has never
  seen, expect it to do worse than shown here.
- Long newspaper pages (up to 38,000 characters) don't fit in `max_new_tokens: 2048`.
  On the English test set, the corpus CER is therefore about 0.6 for every model. Medians,
  and the "fit" columns in `results.csv` (pages under 5,000 characters), avoid this.
- CER here is case- and whitespace-sensitive. NLS (in `results.csv`, as reported by
  CHURRO) ignores both.

## The config file

| Section | What it controls |
|---|---|
| `model` | `name` (any Hub model id), `quantization` (`none`, `4bit` = QLoRA, `8bit`), `attn_implementation`, and for Qwen models `min_pixels`/`max_pixels` |
| `data` | where the data comes from (`hub`, `folder` or `xml`; or a `sources:` list to combine them). For `hub`: `data_files` (download only some files) and `filters` (keep matching rows). `churro_output` (`text` or `xml`) for CHURRO-DS. Also: column names, `prompt`, `system_prompt`, `max_image_size`, and `max_train_samples` / `max_eval_samples` / `max_test_samples`. For `xml`: `unit`, `include_types` / `exclude_types`, `xml_exclude`, `image_path`, `crop_padding`, `mask_lines`, `min_chars` |
| `lora` | `r`, `alpha`, `dropout`, `target_modules`. Remove the whole section for full fine-tuning (needs much more memory) |
| `training` | passed straight to TRL's [`SFTConfig`](https://huggingface.co/docs/trl/sft_trainer#trl.SFTConfig), so any `TrainingArguments` option works here |
| `predict` | `max_new_tokens`, and optionally a different `quantization` for inference |
| `train_on_prompt` | default `false`: the model is trained only on the answer, not on the prompt |

## Troubleshooting

- **`CUDA out of memory`** – in this order: lower `per_device_train_batch_size`
  to 1 (and raise `gradient_accumulation_steps` to keep the same effective
  batch); set `data.max_image_size` (e.g. 1024 or 768) or `model.max_pixels`
  for Qwen; use `quantization: 4bit`; request a bigger GPU (`--constraint=gpu80` on Della).
- **`We couldn't connect to 'https://huggingface.co'` / `LocalEntryNotFoundError`** –
  the model or dataset isn't in the cache. Run `python fetch.py config <cfg>` on
  the login node, and make sure `HF_HOME` is the same there and in the job
  (`setup.sh` puts it in `~/.bashrc`).
- **`Version 2 of 'kernels-community/...' is not available in the local cache`** –
  newer transformers versions try to download optimized "hub kernels" when they
  load a model. This repo turns them off (`model.use_kernels: false`, and
  `USE_HUB_KERNELS=0` in `job_env.sh`). If you see this error, you are probably
  loading a model outside these scripts.
- **Job ended with `TIMEOUT`** – raise `--time`, then continue from the last
  checkpoint: `sbatch train.slurm configs/x.yaml --resume`.
- **Gated models (Gemma, Llama)** – accept the license on the model's Hugging Face
  page, run `hf auth login` on the login node, then `fetch.py model`.
- **`Skipped N XML file(s)`** – the warning lists why. Usually the image isn't
  there: re-export from eScriptorium with *Include images* ticked, or set
  `data.image_path`. METS files and duplicate versions of the same page are
  skipped on purpose.
- **`N answer(s) hit max_new_tokens`** – `predict.py` says how many were repetition
  loops and how many were cut off. See [Check transcriptions without ground truth](#check-transcriptions-without-ground-truth-optional).
- **Tracking runs with Weights & Biases** – set `report_to: wandb` and
  `export WANDB_MODE=offline` in the Slurm script. Afterwards, upload from the login node with `wandb sync wandb/offline-run-*`.

## Files

| File | Purpose |
|---|---|
| `setup.sh` | one-time environment setup |
| `environment.yml` | conda environment (`trl`) |
| `fetch.py` | login node: download models/datasets (Hub, HTR-United, Zenodo), upload results |
| `find_data.py` | search CHURRO-DS and HTR-United by language, period, script and type; write a config |
| `churro.py` | CHURRO-DS helpers: XML to plain text, and the metadata index |
| `manifest.py` | records which data (as references) each model was trained and tested on |
| `.claude/skills/find-training-data/` | Claude Code skill that runs `find_data.py` for you |
| `train.py` / `train.slurm` | fine-tune with LoRA/QLoRA |
| `job_env.sh` | shared Slurm job setup: environment, offline mode, GPU checks |
| `predict.py` / `predict.slurm` | score on the test split, or run on new images |
| `verify.py` / `verify.slurm` | optional: check transcriptions or training pages against the page image (ocr-decision-0.8b) |
| `merge.py` | merge a LoRA adapter into the base model |
| `data.py` | load Hub, folder or XML data, build chat messages. `python data.py <config>` previews what a config reads |
| `htr_xml.py` | read ALTO and PAGE XML; crop lines and regions |
| `common.py` | model loading and the training collator |
| `experiments/` | the learning-curve experiment behind [Usage](#usage-how-much-data-and-time): runner, configs, results, charts |
| `configs/` | example configs: smoke test; the walkthrough's `escriptorium_lines`, `escriptorium_plus_churro` and `churro3b_my_pages`; a CHURRO subset; an HTR-United dataset; a folder of images; the TRL cookbook (ChartQA) |

## Further reading

- [Fine-Tuning a VLM with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl), the cookbook this repo is based on
- [TRL SFTTrainer docs](https://huggingface.co/docs/trl/sft_trainer)
- [Princeton Research Computing: Hugging Face on the clusters](https://researchcomputing.princeton.edu/support/knowledge-base/hugging-face)
- [Princeton Research Computing: Slurm](https://researchcomputing.princeton.edu/support/knowledge-base/slurm)
