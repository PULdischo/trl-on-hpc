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
- **Your data, two ways:** a dataset on the Hugging Face Hub, or a folder of
  images with transcriptions or answers next to them.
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

Put your data under `data/` (this folder is ignored by git). There are two layouts.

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

## The config file

| Section | What it controls |
|---|---|
| `model` | `name` (any Hub model id), `quantization` (`none`, `4bit` = QLoRA, `8bit`), `attn_implementation`, and for Qwen models `min_pixels`/`max_pixels` |
| `data` | where the data comes from (`hub` or `folder`), column names, `prompt`, `system_prompt`, `max_image_size`, and `max_train_samples` / `max_eval_samples` / `max_test_samples` |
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
- **Tracking runs with Weights & Biases** – set `report_to: wandb` and
  `export WANDB_MODE=offline` in the Slurm script. Afterwards, upload from the login node with `wandb sync wandb/offline-run-*`.

## Files

| File | Purpose |
|---|---|
| `setup.sh` | one-time environment setup |
| `environment.yml` | conda environment (`trl`) |
| `fetch.py` | login node: download models/datasets, upload results |
| `train.py` / `train.slurm` | fine-tune with LoRA/QLoRA |
| `job_env.sh` | shared Slurm job setup: environment, offline mode, GPU checks |
| `predict.py` / `predict.slurm` | score on the test split, or run on new images |
| `merge.py` | merge a LoRA adapter into the base model |
| `data.py` | load Hub or folder data, build chat messages |
| `common.py` | model loading and the training collator |
| `configs/` | example configs: smoke test, cookbook reproduction, your own folder |

## Further reading

- [Fine-Tuning a VLM with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl), the cookbook this repo is based on
- [TRL SFTTrainer docs](https://huggingface.co/docs/trl/sft_trainer)
- [Princeton Research Computing: Hugging Face on the clusters](https://researchcomputing.princeton.edu/support/knowledge-base/hugging-face)
- [Princeton Research Computing: Slurm](https://researchcomputing.princeton.edu/support/knowledge-base/slurm)
