# Files in the repository

What each file does. Most of the time you only need `fetch.py`, `data.py`, the two Slurm
scripts and a config.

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
| `prepare.py` | before transcribing: PDFs to page images, split photos of two-page spreads, cut long scrolls into tiles |
| `predict.py` / `predict.slurm` | score on the test split, run on new images, or fill in the text of ALTO/PAGE XML (`--xml`); `sbatch --array=1-N predict.slurm ...` splits a large collection over N jobs |
| `analysis.py` | break transcription errors down by kind of character (plain letters, special letters, abbreviation marks) |
| `handrit.py` | list, download, match (`align`) and size-check page images from handrit.is for existing PAGE/ALTO ground truth; `check` also finds wrong image sizes in any PAGE folder |
| `api_predict.py` | score frontier models (Princeton AI Sandbox) on a config's test split, the same way as `predict.py`; refuses data marked as not for APIs ([`api_allowed`](config.md#api_allowed)) |
| `verify.py` / `verify.slurm` | optional: check transcriptions or training pages against the page image (ocr-decision-0.8b) |
| `merge.py` | merge a LoRA adapter into the base model |
| `data.py` | load Hub, folder or XML data, build chat messages. `python data.py <config>` previews what a config reads |
| `htr_xml.py` | read ALTO and PAGE XML; crop lines and regions; write transcriptions back into the XML |
| `common.py` | model loading and the training collator |
| `experiments/` | the experiments behind the [guidance](../guidance/how-much-data.md) and [case studies](../case-studies/index.md): learning curves (`learning_curves.py`), model comparison (`model_size.py`), Old Norse (`icelandic.py`), Dutch archives (`dutch_archive.py`), Icelandic print (`icelandic_print.py`), vision or language (`case_c.py`, `vision_default.py`); the pilot case studies (`pilots.py`, results in `pilots_results.csv`); the [kinds of errors](../guidance/kinds-of-errors.md) counted with [misnomer](https://github.com/apjanco/misnomer) (`semantic_errors.py`, run with `semantic_errors.slurm`; tables from `error_kinds.py`, in `error_kinds.csv`; CHURRO-3B and its base model in `predictions/churro_vs_base/`); the plan and results (`CASE_STUDIES_PLAN.md`, `*_results.csv`), configs and charts |
| `configs/` | example configs: smoke test; the walkthrough's `escriptorium_lines`, `escriptorium_plus_churro` and `churro3b_my_pages`; a CHURRO subset; an HTR-United dataset; a folder of images; the TRL cookbook (ChartQA) |
