# Troubleshooting

Each section starts with the message or symptom you see, then gives the usual cause and
the fix. Job logs are in `logs/<job-name>-<jobid>.out`.

## `CUDA out of memory`

The model, a batch of images, or both don't fit on the GPU. Try these fixes in order:

1. Lower `per_device_train_batch_size` to 1, and raise `gradient_accumulation_steps` to
   keep the same effective batch size.
2. Set `data.max_image_size` (for example 1024 or 768), or `model.max_pixels` for Qwen
   models.
3. Use `quantization: 4bit`.
4. Request a bigger GPU: `--constraint=gpu80` on Della.

## `We couldn't connect to 'https://huggingface.co'` or `LocalEntryNotFoundError`

The model or dataset isn't in the download cache, and compute nodes have no internet. Run
`python fetch.py config <config.yaml>` on the login node. Make sure `HF_HOME` is the same
there and in the job; `setup.sh` sets it in `~/.bashrc`.

## `Version 2 of 'kernels-community/...' is not available in the local cache`

Newer Transformers versions try to download optimized "hub kernels" when they load a
model. This repository turns them off (`model.use_kernels: false`, and
`USE_HUB_KERNELS=0` in `job_env.sh`). If you see this error, you are probably loading a
model outside these scripts.

## The job ended with `TIMEOUT`

The job ran longer than its `--time`. Submit it again with a longer `--time`, and continue
from the last saved checkpoint:

```bash
sbatch --time=08:00:00 train.slurm configs/x.yaml --resume
```

## A gated model won't download (Gemma, Llama)

Accept the license on the model's Hugging Face page, run `hf auth login` on the login
node, then run `python fetch.py model <model-id>` again.

## Line crops are blank, or the model writes the same line for every input

The XML probably states a different image size from the real one. If the coordinates are
in the real image's pixels but the header says otherwise, every line is cut from the wrong
place. One public Kurrent dataset declares twice the real size.

To check:

1. Look at the crops that `python data.py <config.yaml>` saves in `checks/preview/`.
2. Run `python handrit.py check <folder>`. It works on any folder of PAGE XML, not only
   handrit.is data, and lists every page whose image size differs from the XML's.

## `Skipped N XML file(s)`

The warning lists why. Usually the image isn't there: export again from eScriptorium with
*Include images* ticked, or set `data.image_path`. METS files and duplicate versions of the
same page are skipped on purpose.

## `N answer(s) hit max_new_tokens`

Some answers reached the token limit. `predict.py` says how many were repetition loops and
how many were cut off because the page is long. See
[Loops and cut-offs](../using-models.md#loops-and-cut-offs).

## Training is much slower than expected

Large images are the usual cause: unresized scans of 4,000–8,800 px made our training runs
up to 8 times slower. Set `max_image_size: 1536` at the top of `data:`, not inside one
source, where it is ignored when you combine sources.

## Tracking runs with Weights & Biases

Set `report_to: wandb` in `training:`, and add `export WANDB_MODE=offline` to the Slurm
script, because compute nodes have no internet. Afterwards, upload the runs from the login
node:

```bash
wandb sync wandb/offline-run-*
```
