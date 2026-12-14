# The config file

Every run is set up by one YAML file in `configs/`. The same file is passed to `data.py`,
`fetch.py`, `train.slurm` and `predict.slurm`, so the data, model and settings always
match. Copy an example config and change it rather than writing one from scratch.

## An example

This is `configs/escriptorium_lines.yaml`, shortened. It trains Qwen3-VL-8B on single
lines from an eScriptorium export:

```yaml
model:
  name: Qwen/Qwen3-VL-8B-Instruct   # any model id on the Hugging Face Hub
  quantization: none

data:
  source: xml                  # ALTO and PAGE are both detected
  path: data/my_export
  unit: line                   # line | region | page
  exclude_types: [GraphicZone, SealZone, DigitizationArtefactZone]
  test_fraction: 0.1           # of pages: no page is split between train and test

lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: preset:language+vision

training:
  output_dir: outputs/escriptorium_lines
  num_train_epochs: 3
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 2
  learning_rate: 1.0e-4

predict:
  max_new_tokens: 128          # one line; raise it for whole pages
  retry_loops: {no_repeat_ngram_size: 12}
```

The sections are described below.

## `model`

- `name`: any image-text-to-text model id on the Hugging Face Hub.
- `quantization`: `none`, `4bit` (QLoRA, for large models on smaller GPUs) or `8bit`.
- `attn_implementation`, and for Qwen models `min_pixels` and `max_pixels`.
- `chat_template_kwargs`: for example `{enable_thinking: false}` for Qwen3.5 and later
  models, which would otherwise "think" before answering.
- `tokenizer_subfolder`: use a repository's plain tokenizer instead of its custom code,
  for example `tokenizer-compat` for Qwen4.
- `max_memory_per_gpu`: for example `60GiB`, to split a large model evenly over several
  GPUs for prediction.

## `data`

Where the data comes from: `source: hub`, `folder` or `xml`, or a `sources:` list to combine
several. [Data formats and options](../data.md) describes each one.

- For `hub`: the column names, `data_files` (download only some files) and `filters` (keep
  matching rows). `churro_output` (`text` or `xml`) for CHURRO-DS.
- For `xml`: `unit`, `include_types` and `exclude_types`, `xml_exclude`, `image_path`,
  `crop_padding`, `mask_lines`, `min_chars`, and `char_map` to convert one source's
  transcription conventions to another's.
- For all sources: `prompt`, `system_prompt`, `max_image_size`, and `max_train_samples`,
  `max_eval_samples` and `max_test_samples`.

/// warning | Set `max_image_size`, `system_prompt` and `churro_output` at the top of `data:`
When you combine sources, these three apply to all of them. Set inside one source, they
are ignored, and `data.py` prints a warning.
///

## `lora`

LoRA trains a small set of extra weights instead of the whole model. Remove the whole
section for full fine-tuning, which needs much more memory.

- `r`, `alpha`, `dropout`: the size and strength of the LoRA weights. `r: 16`, `alpha: 32`
  worked in all our experiments.
- `target_modules`: which layers to adapt. A list of layer names, a regular expression, or
  a preset:

| Preset | Adapts |
|---|---|
| `preset:language+vision` | the language model and the whole vision tower. **The default in the example configs** |
| `preset:language` | the language model only |
| `preset:vision` | the vision tower only |
| `preset:vision_mlp` | the vision tower's MLP layers only. `language+vision_mlp` was the earlier default |
| `preset:merger` | the projector between the vision tower and the language model |

Combine presets with `+`. Presets work across Qwen2.5-VL, Qwen3-VL and Qwen3.5 and later;
a plain list of layer names can silently miss the vision tower on Qwen3 models.

Training the whole vision tower gave 3–8% lower error rates than `language+vision_mlp` on
lines, and was no worse on pages, at almost no extra cost
([details](../case-studies/vision-or-language.md#should-the-default-train-the-whole-vision-tower)).

## `training`

Passed straight to TRL's [`SFTConfig`](https://huggingface.co/docs/trl/sft_trainer#trl.SFTConfig),
so any Hugging Face `TrainingArguments` option works here: `output_dir`,
`num_train_epochs`, batch sizes, `learning_rate`, saving and evaluation steps, `seed`, and
`report_to` for experiment tracking.

## `predict`

- `max_new_tokens`: the longest answer allowed. 128 is enough for a line; whole pages need
  2,048–4,096.
- `retry_loops`: generate answers that end in a repetition loop again with these settings
  (see [Check transcriptions without ground truth](../using-models.md#loops-and-cut-offs)).
- `generate`: generation settings for every answer.
- `quantization`: a different quantization for prediction than for training.
- `unicode_normalize`: `NFC`, `NFD`, `NFKC` or `NFKD`. Before scoring, convert the prediction and the
  reference to this Unicode form, so that a letter with an accent counts as the same whether it is
  stored as one character or as a letter plus a combining mark. Use `NFC` for transcriptions with
  diacritics, vowel points or stacked marks, unless the difference between the two forms matters
  to your transcription rules.

## `api_allowed`

Set `api_allowed: false` for data that must not leave the cluster: unpublished material, images
under restrictive terms, or anything with personal information. `api_predict.py` then refuses
the config before it sends anything.

`api_predict.py` also refuses data in a folder that contains a file named `NO_API` (or below
such a folder). Put one in each folder of material that must stay local; it then protects every
config that reads it. `api_allowed: true` in a config lifts that block, once you have checked
that you may send the images to the API provider.

## `verify`

`threshold`: when `--verify` flags a transcription, for example `verify: {threshold: 0.6}`,
or per check: `{threshold: {omission: 0.6}}`. See
[Hallucinated, missing or looping text](../using-models.md#hallucinated-missing-or-looping-text).

## `train_on_prompt`

Default `false`: the model is trained only on the answer, not on the prompt.
