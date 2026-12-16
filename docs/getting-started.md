# Getting started

This page takes you from a new account to a first fine-tuned model. You run a small
test that trains for 10 steps, so you know the setup works before you spend GPU hours on
your own data.

In this guide, you will:

- connect to a Princeton cluster,
- install the software once, in your scratch folder,
- train and score a tiny test model with Slurm,
- learn which GPU to ask for.

It takes about 30 minutes, most of it waiting for the installation.

## Prerequisites

- A Princeton Research Computing account. Anyone at Princeton can
  [request access to Adroit](https://forms.rc.princeton.edu/registration/?q=adroit) for
  coursework and small projects; for Della, ask your PI.
- The university VPN, if you are off campus.
- Basic use of a terminal: changing folders and running commands.

## Step 1: Connect to the cluster

Choose one of these:

- **In the browser:** go to [myadroit.princeton.edu](https://myadroit.princeton.edu)
  (or [mydella.princeton.edu](https://mydella.princeton.edu)) and choose
  *Clusters → Shell Access*.
- **With SSH,** from a terminal on your computer, replacing `<YourNetID>` with your NetID:

```bash
ssh <YourNetID>@adroit.princeton.edu      # or della.princeton.edu
```

You are now on a *login node*: a shared machine with internet access, for downloads and
editing. GPU work runs elsewhere, as Slurm jobs.

## Step 2: Install the software (once)

Work in your scratch folder, because your home folder is too small for models.

- **Adroit:** `/scratch/network/<YourNetID>`.
- **Della:** a folder under your faculty sponsor's, `/scratch/gpfs/<PI>/<YourFolder>`,
  for example `/scratch/gpfs/MM4/jsmith`. Create it once with
  `mkdir /scratch/gpfs/<PI>/<YourFolder>`. Some older accounts have
  `/scratch/gpfs/<YourNetID>` instead.

Run these commands on the login node:

```bash
cd /scratch/network/$USER          # Della: cd /scratch/gpfs/<PI>/<YourFolder>
git clone https://github.com/PULdischo/trl-on-hpc.git
cd trl-on-hpc
bash setup.sh
source ~/.bashrc
conda activate trl
```

`setup.sh` finds your scratch folder from where you cloned the repo. If it picks the
wrong one, name it: `bash setup.sh --pi <PI> --name <YourFolder>` on Della, or
`bash setup.sh --scratch <folder>` anywhere. It moves the conda, pip, uv and Hugging Face caches to scratch, so downloads don't
fill your home folder, and creates a conda environment called `trl` from
`environment.yml`. This takes 10–15 minutes. The first `import torch` can take several
more minutes, because the scratch file system is slow to read many small files for the
first time. Later runs are faster.

/// note | Prefer uv?
Run `uv venv --python 3.12 .venv` and install the `pip:` packages listed in
`environment.yml` into it. The Slurm scripts use `.venv` automatically when it exists.
///

/// note | If `module load anaconda3/2026.7` fails
Run `module avail anaconda3` and change the version in `setup.sh`, `train.slurm` and
`predict.slurm` to one your cluster has.
///

## Step 3: Run a 10-minute test

Before you queue a long job, check that everything works. The smoke test trains
Qwen2-VL-2B, a small model, for 10 steps on 64 chart questions from ChartQA.

First, download the model and data on the login node. Compute nodes have no internet, so
everything a job needs must be downloaded beforehand:

```bash
python fetch.py config configs/smoke_test.yaml
```

Then submit the training job:

```bash
sbatch train.slurm configs/smoke_test.yaml
```

On Della, use the `gpu-test` lane instead, where short test jobs usually start within
minutes:

```bash
sbatch --qos=gpu-test --time=00:30:00 train.slurm configs/smoke_test.yaml
```

`sbatch` prints a job ID. Check on the job with `squeue --me`, and follow its log with
`tail -f logs/trl-train-<jobid>.out` (press `Ctrl+C` to stop following). When training
finishes, the log ends with:

```text
Saved LoRA adapter to outputs/smoke_test/final
```

That folder is your *adapter*: the small set of weights that training changed. Now
score the fine-tuned model on the test examples:

```bash
sbatch predict.slurm configs/smoke_test.yaml --adapter outputs/smoke_test/final
```

The end of `logs/trl-predict-<jobid>.out` reports the scores and where the predictions
went. After only 10 steps the scores mean little; the test only shows that training and
prediction both work.

After any job, `jobstats <jobid>` shows how much of the GPU and memory it actually used.
Use that to size your next request.

/// warning | Don't run GPU work on login or vis nodes
Login and vis nodes are shared by everyone on the cluster. Run training and prediction
only with `sbatch`, as above.
///

## Step 4: Choose a GPU for real runs

| Cluster | Ask for | Gets you |
|---|---|---|
| Adroit | `--gres=gpu:1` | an A100 with 40 or 80 GB |
| Della | `--constraint=gpu80` | an A100 with 80 GB. Needed for models above about 10B parameters (27B and up: 4-bit for training, or 2 GPUs for prediction) |
| Della | `--constraint="gpu40&nomig"` | a whole A100 with 40 GB. Enough for 2–8B models with LoRA (Qwen3-VL-8B peaked at 31 GB) |

On Della, a bare `--gres=gpu:1` may give you a *MIG slice*: one share of an A100 that is
split between users. That works for single-GPU jobs but not for multi-GPU training, so
`job_env.sh` stops the job early if that happens.

Don't set `--partition` on Della: the scheduler picks one from your `--gres`,
`--constraint` and `--time`. Shorter `--time` requests start sooner, so ask for about
1.5 times what you expect the job to take.

## Next steps

- Follow the [walkthrough](walkthrough.md) to train a transcription model on your own
  pages.
- Read [Data formats and options](data.md) to see which formats you can train from.
- Not sure fine-tuning is worth it for your collection? Start with the
  [decision guide](guidance/decide.md).
