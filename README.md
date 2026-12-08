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
- **Before/after scores** (exact match, ChartQA-style relaxed accuracy, and
  character error rate for OCR/HTR), so you can tell whether fine-tuning helped.
- **Slurm scripts** that work offline on compute nodes, and use several GPUs
  when you request them.

You set up a run with one YAML file in `configs/`, so you don't have to edit Python.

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

## 4. Reproduce the cookbook: Qwen2-VL-7B on ChartQA

`configs/chartqa_qwen2vl_7b.yaml` uses the cookbook's settings: QLoRA (4-bit),
LoRA rank 8 on `q_proj`/`v_proj`, 3 epochs on 10% of ChartQA, and an effective
batch size of 32. It needs an 80 GB GPU. On Della, turn on
`#SBATCH --constraint=gpu80` in `train.slurm` (remove one `#`) and set
`--time=06:00:00`.

```bash
python fetch.py config configs/chartqa_qwen2vl_7b.yaml

sbatch predict.slurm configs/chartqa_qwen2vl_7b.yaml --no-adapter     # baseline
sbatch train.slurm   configs/chartqa_qwen2vl_7b.yaml
# ...when training is done:
sbatch predict.slurm configs/chartqa_qwen2vl_7b.yaml --adapter outputs/chartqa_qwen2vl_7b/final
```

Each predict job writes every prediction to `predictions/*.jsonl` and prints a
summary to the end of its log:

```
  exact_match    0.xxxx
  relaxed_match  0.xxxx      <- the usual ChartQA metric (numbers within 5%)
  cer            0.xxxx      <- character error rate, lower is better
```

## 5. Use your own data

Put your data under `data/` (this folder is ignored by git). There are three
layouts: image + text pairs, `metadata.jsonl`, and ALTO / PAGE XML (see
[below](#transcriptions-from-escriptorium-transkribus-or-htr-united)).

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
and follow the same steps as above. `fetch.py config` only downloads the model,
because the data is already on disk.

**A dataset on the Hugging Face Hub** works too. Set `source: hub`, `name:`, the
split names, and which columns hold the image, the prompt, and the answer. See
`configs/chartqa_qwen2vl_7b.yaml`.

### Transcriptions from eScriptorium, Transkribus, or HTR-United

If you have transcribed documents in [eScriptorium](https://escriptorium.inria.fr)
or Transkribus, you already have training data. Export it as **ALTO** or **PAGE**
XML with images. In eScriptorium, select the pages, click *Export*, choose
ALTO or PAGE, and tick *Include images*. Then unzip the export under `data/`:

```bash
unzip export_doc123_my_letters_alto.zip -d data/my_letters
```

Each XML file describes one page: where each text region and line is on the
image, and its transcription. Both formats are detected automatically. Choose
what the model sees with `data.unit`:

| `unit` | One training example is... | Good for |
|---|---|---|
| `line` | one line, cropped from the page → its text | classic HTR. You get many small examples, which train fast and need little memory |
| `region` | one text region (a column, a marginal note) → its lines | keeping some layout context |
| `page` | the whole page → all its text, line by line | transcribing whole pages in one go, as vlms-on-hpc does. Needs more GPU memory |

Copy `configs/htr_alto_lines.yaml` and set `data.path`. Other useful options:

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

**How much data do I need?** For a narrow task (one archive, one hand, one kind
of question), a few hundred good examples often make a clear difference. Always
compare against the `--no-adapter` baseline, because sometimes a better prompt is enough.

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
| `merge.py` | merge a LoRA adapter into the base model |
| `data.py` | load Hub, folder or XML data, build chat messages |
| `htr_xml.py` | read ALTO and PAGE XML; crop lines and regions |
| `common.py` | model loading and the training collator |
| `configs/` | example configs: smoke test, cookbook reproduction, your own folder, ALTO/PAGE lines, a CHURRO subset |

## Further reading

- [Fine-Tuning a VLM with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl), the cookbook this repo is based on
- [TRL SFTTrainer docs](https://huggingface.co/docs/trl/sft_trainer)
- [Princeton Research Computing: Hugging Face on the clusters](https://researchcomputing.princeton.edu/support/knowledge-base/hugging-face)
- [Princeton Research Computing: Slurm](https://researchcomputing.princeton.edu/support/knowledge-base/slurm)
