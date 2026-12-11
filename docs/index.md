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

## Where to start

- **New here?** [Get started](getting-started.md): connect to the cluster, set up once,
  and run a 10-minute smoke test. Then follow the [walkthrough](walkthrough.md), which
  trains a transcription model from an eScriptorium export, from CHURRO-DS, or from both.
- **Deciding whether to fine-tune at all?** Start with the [decision guide](guidance/decide.md): fine-tune, use a specialist, or call an API. Then see [how much data and time](guidance/how-much-data.md)
  it takes, and [which model](guidance/choosing-a-model.md) to start from, including
  frontier APIs.
- **Worked examples:** [case studies](case-studies/index.md) on real collections.
- **Why this tool?** [Why TRL?](why-trl.md)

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

## Further reading

- [Fine-Tuning a VLM with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl), the cookbook this repo is based on
- [TRL SFTTrainer docs](https://huggingface.co/docs/trl/sft_trainer)
- [Princeton Research Computing: Hugging Face on the clusters](https://researchcomputing.princeton.edu/support/knowledge-base/hugging-face)
- [Princeton Research Computing: Slurm](https://researchcomputing.princeton.edu/support/knowledge-base/slurm)
