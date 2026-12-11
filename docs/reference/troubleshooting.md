# Troubleshooting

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
- **Line crops are blank, or the model writes the same line for every input** – the XML
  probably states a different image size from the real one. If the coordinates are in the
  real image's pixels but the header says otherwise, every line is cut from the wrong place
  (one public Kurrent set declares twice the real size). Look at the crops `python data.py
  <config>` saves in `checks/preview/`, and run `python handrit.py check <folder>` (it works
  on any folder of PAGE XML): it lists every page whose image size differs from the XML's.
- **`Skipped N XML file(s)`** – the warning lists why. Usually the image isn't
  there: re-export from eScriptorium with *Include images* ticked, or set
  `data.image_path`. METS files and duplicate versions of the same page are
  skipped on purpose.
- **`N answer(s) hit max_new_tokens`** – `predict.py` says how many were repetition
  loops and how many were cut off. See [Check transcriptions without ground truth](../using-models.md#check-transcriptions-without-ground-truth-optional).
- **Tracking runs with Weights & Biases** – set `report_to: wandb` and
  `export WANDB_MODE=offline` in the Slurm script. Afterwards, upload from the login node with `wandb sync wandb/offline-run-*`.
