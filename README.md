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


**Documentation: <https://puldischo.github.io/trl-on-hpc/>**

## Quick start

On Della, in your scratch folder under your faculty sponsor's (on Adroit, `/scratch/network/$USER`):

```bash
cd /scratch/gpfs/<PI>/<YourFolder>                           # e.g. /scratch/gpfs/MM4/jsmith
git clone https://github.com/PULdischo/trl-on-hpc.git
cd trl-on-hpc
bash setup.sh && source ~/.bashrc && conda activate trl     # once, 10-15 minutes

python fetch.py config configs/smoke_test.yaml               # login node: download model + data
sbatch --qos=gpu-test --time=00:30:00 train.slurm configs/smoke_test.yaml
```

The smoke test trains Qwen2-VL-2B for 10 steps on 64 ChartQA examples. Then follow the
[walkthrough](https://puldischo.github.io/trl-on-hpc/walkthrough/) to train a transcription model from an eScriptorium export,
from CHURRO-DS, or from both. You set up each run with one YAML file in `configs/`.

## In the docs

| | |
|---|---|
| [Getting started](https://puldischo.github.io/trl-on-hpc/getting-started/) | connect to the cluster, set up, check that everything works, choose a GPU |
| [Walkthrough](https://puldischo.github.io/trl-on-hpc/walkthrough/) | a transcription model from eScriptorium, from CHURRO-DS, or both |
| [Data formats](https://puldischo.github.io/trl-on-hpc/data/) | image + text pairs, ALTO / PAGE XML, the Hub; finding more data; combining sources |
| [Use the fine-tuned model](https://puldischo.github.io/trl-on-hpc/using-models/) | transcribe new images, merge, share; check output without ground truth |
| [How much data and time](https://puldischo.github.io/trl-on-hpc/guidance/how-much-data/) | measured learning curves and rules of thumb |
| [Which model?](https://puldischo.github.io/trl-on-hpc/guidance/choosing-a-model/) | open models from 3B to 35B, CHURRO-3B and frontier APIs compared |
| [Case studies](https://puldischo.github.io/trl-on-hpc/case-studies/) | Old Norse manuscripts from 8 pages; Dutch archives |
| [Reference](https://puldischo.github.io/trl-on-hpc/reference/config/) | the config file, troubleshooting, files in this repo |

The docs are the Markdown files in [`docs/`](docs/); see
[Editing these docs](https://puldischo.github.io/trl-on-hpc/reference/editing-docs/).
