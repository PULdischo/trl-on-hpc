# TRL on HPC

Fine-tune an open vision-language model (VLM) on your own images, on Princeton's
research computing clusters (Adroit and Della).

A vision-language model reads an image and writes text about it: a transcription, an
answer, a description. Out of the box, such models read modern print well but stumble on
a 17th-century hand, an abbreviation system or a script they have rarely seen.
Fine-tuning shows the model a few hundred examples of your material, with the right
answers, so that it learns your task.

This repository is the training companion to
[vlms-on-hpc](https://github.com/PULdischo/vlms-on-hpc). That repository *uses* a model
to read images. This one *teaches* a model to do your task better, such as reading a
particular hand, answering questions about charts, or describing objects in your
field's vocabulary. It turns the Hugging Face cookbook
[Fine-Tuning a Vision Language Model with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl)
into scripts that run as Slurm jobs.

## What you get

- **LoRA and QLoRA fine-tuning** of any Hugging Face image-text-to-text model (Qwen2,
  2.5 and 3-VL, Gemma 3, SmolVLM, LLaVA and others) with
  [TRL](https://huggingface.co/docs/trl)'s `SFTTrainer`. LoRA trains a small set of
  extra weights (an *adapter*, typically 50–200 MB) instead of the whole model, so it
  fits on one GPU.
- **Your data, three ways:** a dataset on the Hugging Face Hub, a folder of images with
  transcriptions or answers next to them, or **ALTO or PAGE XML** exported from
  eScriptorium or Transkribus, or downloaded from
  [HTR-United](https://htr-united.github.io). You can combine several sources in one run.
- **More training data** for a language, period or script from
  [CHURRO-DS](https://huggingface.co/datasets/stanford-oval/churro-dataset)
  (about 100,000 historical pages) and HTR-United, downloading only the part you need.
- **Before-and-after scores,** so you can tell whether fine-tuning helped: character
  error rate (CER) for transcription, and exact match and relaxed accuracy for question
  answering.
- **Slurm scripts** that work offline on compute nodes and use several GPUs when you
  request them.

You set up each run with one YAML file in `configs/`, so you don't need to edit Python.

## Who this is for

Researchers, librarians and archivists with a collection of images and some
transcriptions or answers for them. You need a Princeton Research Computing account and
should be comfortable typing commands in a terminal. You don't need machine-learning
experience: the [walkthrough](walkthrough.md) explains each step.

## Where to start

- **Not sure where your project fits?** [Find your use case](use-cases.md): pick the row
  that looks like your material and follow its links.
- **New here?** [Get started](getting-started.md): connect to the cluster, set up once,
  and run a 10-minute test. Then follow the [walkthrough](walkthrough.md), which trains a
  transcription model from an eScriptorium export, from CHURRO-DS, or from both.
- **Not sure whether to fine-tune at all?** The [decision guide](guidance/decide.md)
  compares fine-tuning, a specialist model and a commercial API. Then see
  [how much data and time](guidance/how-much-data.md) it takes and
  [which model](guidance/choosing-a-model.md) to start from.
- **Want to see results on real collections?** Read the [case studies](case-studies/index.md).
- **How do these results compare with published research?** See
  [what the field has found](guidance/related-work.md).
- **Wondering why this uses TRL?** See [Why TRL?](why-trl.md)

## How it works

Downloads happen on a login node, which has internet access. Training and scoring run as
Slurm jobs on GPU compute nodes, which don't.

```text
 login node (has internet)               compute node (GPU, no internet)
 ─────────────────────────               ────────────────────────────────
 bash setup.sh            (once)
 python fetch.py config <cfg>   ──►   sbatch predict.slurm <cfg> --no-adapter   # score the base model
                                       sbatch train.slurm   <cfg>                # fine-tune
                                       sbatch predict.slurm <cfg> --adapter ...  # score the fine-tuned model
 python fetch.py to-hub ...     ◄──   outputs/<run>/final  (your LoRA adapter)
```

The code is tested with TRL 1.19, Transformers 5.27 and PEFT 0.22 (December 2026).

## Further reading

- [Fine-Tuning a VLM with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl), the cookbook this repository is based on
- [TRL `SFTTrainer` documentation](https://huggingface.co/docs/trl/sft_trainer)
- [Princeton Research Computing: Hugging Face on the clusters](https://researchcomputing.princeton.edu/support/knowledge-base/hugging-face)
- [Princeton Research Computing: Slurm](https://researchcomputing.princeton.edu/support/knowledge-base/slurm)
