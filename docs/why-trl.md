# Why TRL?

**In short:** we chose TRL because new vision-language models work with it as soon as
Hugging Face supports them, and because it is a Python library we can extend for archival
data. It is not the fastest tool, but our runs are short enough that speed has not
mattered.

Several open-source tools fine-tune models. A
[2026 survey of the four most used](https://dev.to/ultraduneai/eval-003-fine-tuning-in-2026-axolotl-vs-unsloth-vs-trl-vs-llama-factory-2ohg)
(an opinion piece, not a benchmark) sums them up roughly like this:

| Tool | Strong at | Weaker at |
|---|---|---|
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | Quick start with a web interface; the widest range of supported models, including vision-language models | Uneven documentation; harder to debug |
| [Unsloth](https://github.com/unslothai/unsloth) | Speed and memory on one or two GPUs | New model types can lag; multi-node training still maturing |
| [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | Reproducible YAML configs; multi-GPU and multi-node training | Complex configs; smaller community |
| [TRL](https://huggingface.co/docs/trl) | Training methods beyond plain fine-tuning (preference and reinforcement learning: DPO, GRPO); close fit with the rest of Hugging Face | Slower than specialized tools; its API changes often |

We use TRL because of what this repo needs to do, not because it is fastest:

- **New models work as soon as Hugging Face supports them.** TRL is maintained by
  Hugging Face alongside `transformers` and `peft`. Qwen3-VL and other new
  vision-language models train here as soon as `transformers` can load them, without
  waiting for another tool to add them.
- **It is a library, not an application.** Archival data needs code that tools with
  a fixed config format don't offer: cutting lines out of ALTO/PAGE XML, masking
  neighboring lines, mapping one source's transcription conventions to another's,
  and training only on the transcription, not the prompt. Here that is ordinary
  Python (`htr_xml.py`, `data.py`, `common.py`) around TRL's `SFTTrainer`.
- **It runs as plain Slurm jobs.** There is no web interface or server: a job reads
  a YAML file, trains offline on a compute node and writes an adapter.
- **There is room to grow.** The same library offers preference training (DPO) and
  reinforcement learning (GRPO). These could, for example, train a model on
  scholars' choices between two transcriptions, or reward accurate transcription
  directly, without changing tools.

The costs are the ones the survey names:

- **Speed.** Unsloth is faster on one GPU. Our runs are short enough (minutes to a
  few hours on one A100) that this has not mattered.
- **Changing APIs.** `environment.yml` pins the versions this repo is tested with
  (TRL 1.19, transformers 5.27, PEFT 0.22). Upgrade them together, and re-run the
  [smoke test](getting-started.md#step-3-run-a-10-minute-test) afterwards.
