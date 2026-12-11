# Unfamiliar script or unfamiliar language: which part of the model to train?

A vision-language model has two main parts: a **vision tower** that turns the image into
features, and a **language model** that writes the text. A small **projector** connects
them. LoRA can adapt any of them. When a model reads a script or a language badly, which
part needs the training?

We trained Qwen3-VL-8B on about 2,500 lines of each of four kinds of material, adapting a
different part each time, and scored every version on held-out lines:

| Cell | Script | Language | Data |
|---|---|---|---|
| Medieval French (control) | familiar | familiar enough | CREMMA Medieval ([HTR-United](https://github.com/HTR-United/cremma-medieval)) |
| Old Norse | familiar, with special letters and abbreviation marks | unfamiliar | Bifrost + OICEN-HTR AM 519 a 4to (2,786 lines; see the [Old Norse case study](old-norse.md)) |
| German Kurrent | unfamiliar | familiar | Tübingen Senate minutes 1799–1847 ([ubtue/Ground-Truth](https://github.com/ubtue/Ground-Truth), CC0); one volume held out |
| Syriac | unfamiliar | unfamiliar | MS Jerusalem SMM 36, 12th–14th c. ([Zenodo](https://doi.org/10.5281/zenodo.18157525), CC BY 4.0); the last 13 scans held out |

LoRA targets (`lora.target_modules`):

| Arm | Preset | Layers adapted |
|---|---|---|
| Vision tower only | `preset:vision` | 108 |
| Language model only | `preset:language` | 252 |
| Both | `preset:language+vision` | 360 |
| Both + projector | `preset:language+vision+merger` | 368 |

The repo's default, `preset:language+vision_mlp`, adapts the language model and only the
MLP layers of the vision tower (306 layers).

## Results

Character error rate on held-out lines (3 epochs, LoRA r=16, learning rate 1e-4):

| Cell | Untrained | Vision tower only | Language model only | Both | Both + projector |
|---|---|---|---|---|---|
| Medieval French | 0.280 | 0.125 | 0.191 | **0.091** | **0.091** |
| Old Norse | 0.425 | 0.161 | 0.212 | **0.116** | 0.123 |
| German Kurrent | *being re-run* | | | | |
| Syriac | 1.55 | 0.165 | 0.300 | **0.144** | **0.144** |
| Syriac, another manuscript (ÖNB Cod. Syr. 1, Serto) | 1.58 | 0.591 | 0.562 | 0.441 | **0.430** |

For Old Norse, the repo's default targets gave 0.120 on the same data.

**What this shows so far:**

- **Train both parts.** Adapting both towers was best in every cell, by a clear margin
  over either alone.
- **The vision tower matters more than expected, even for an unfamiliar language.** Alone,
  it beat the language model alone on every cell's own test lines, including Old Norse, where we expected
  the language side to matter most. Reading new letter shapes, ligatures and abbreviation
  marks is mostly a visual problem.
- **The projector adds nothing.** Adapting it on top of both towers changed nothing or
  made things slightly worse.
- **Training on one scribe does not teach a script.** On a second Syriac manuscript, in a
  different hand and script variant (Serto rather than Estrangela), every model made 2 to
  4 times as many errors, and the vision tower alone did no better than the language model
  alone. Train on the hands you need to read.
- **Untrained, the model cannot read Syriac at all:** it answers in Arabic script (CER above
  1). 2,500 lines from one manuscript brought it to 0.14.

Whether the default should change from `language+vision_mlp` to `language+vision` is being
tested across more material; see the [plan](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/CASE_STUDIES_PLAN.md).

The runner is
[`experiments/case_c.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/case_c.py);
results are in
[`experiments/case_c_results.csv`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/case_c_results.csv).
