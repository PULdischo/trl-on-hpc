# The config file

| Section | What it controls |
|---|---|
| `model` | `name` (any Hub model id), `quantization` (`none`, `4bit` = QLoRA, `8bit`), `attn_implementation`, and for Qwen models `min_pixels`/`max_pixels`. `chat_template_kwargs` (e.g. `{enable_thinking: false}` for Qwen3.5+ models that would otherwise "think" first), `tokenizer_subfolder` (use a repo's plain tokenizer instead of its custom code, e.g. `tokenizer-compat` for Qwen4), `max_memory_per_gpu` (e.g. `60GiB`, to split a large model evenly over several GPUs for prediction) |
| `data` | where the data comes from (`hub`, `folder` or `xml`; or a `sources:` list to combine them). For `hub`: `data_files` (download only some files) and `filters` (keep matching rows). `churro_output` (`text` or `xml`) for CHURRO-DS. Also: column names, `prompt`, `system_prompt`, `max_image_size`, and `max_train_samples` / `max_eval_samples` / `max_test_samples`. For `xml`: `unit`, `include_types` / `exclude_types`, `xml_exclude`, `image_path`, `crop_padding`, `mask_lines`, `min_chars` |
| `lora` | `r`, `alpha`, `dropout`, `target_modules`: a list of layer names, a regex, or a preset: `preset:language+vision_mlp` (the default in the example configs), `preset:language`, `preset:vision`, `preset:vision_mlp`, `preset:merger` (the vision–language projector); combine them with `+`. Presets work across Qwen2.5-VL, Qwen3-VL and Qwen3.5+/4; a plain name list can silently miss the vision tower on Qwen3 models. Remove the whole section for full fine-tuning (needs much more memory) |
| `training` | passed straight to TRL's [`SFTConfig`](https://huggingface.co/docs/trl/sft_trainer#trl.SFTConfig), so any `TrainingArguments` option works here |
| `predict` | `max_new_tokens`, and optionally a different `quantization` for inference |
| `train_on_prompt` | default `false`: the model is trained only on the answer, not on the prompt |
