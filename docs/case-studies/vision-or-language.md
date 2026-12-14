---
use_cases: [M1, M4]
---

# Unfamiliar script or unfamiliar language: which part of the model to train?

A vision-language model has two main parts: a **vision tower** that turns the image into
features, and a **language model** that writes the text. A small **projector** connects
them. LoRA can adapt any of them. When a model reads a script or a language badly, which
part needs the training?

**In short:** train both, and above all train the vision tower. Reading new letter shapes,
ligatures and abbreviation marks turned out to be mostly a visual problem, even for a
language the model did not know. Training the whole vision tower, not only part of it,
was slightly better everywhere and is now the default.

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

The repo's earlier default, `preset:language+vision_mlp`, adapts the language model and only
the MLP layers of the vision tower (306 layers). After the tests below, the example configs
now use `preset:language+vision`.

## Results

Character error rate on held-out lines (3 epochs, LoRA r=16, learning rate 1e-4):

| Cell | Untrained | Vision tower only | Language model only | Both | Both + projector | Earlier default |
|---|---|---|---|---|---|---|
| Medieval French | 0.280 | 0.125 | 0.191 | **0.091** | **0.091** | 0.099 |
| Old Norse | 0.425 | 0.161 | 0.212 | **0.116** | 0.123 | 0.122 |
| German Kurrent | 0.607 | 0.187 | 0.317 | **0.137** | 0.144 | 0.144 |
| Syriac | 1.55 | 0.165 | 0.300 | **0.144** | **0.144** | 0.149 |
| Syriac, another manuscript (ÖNB Cod. Syr. 1, Serto) | 1.58 | 0.591 | 0.562 | 0.441 | **0.430** | 0.446 |

### What this shows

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
- **Knowing the language is not enough to read the script.** The model knows 19th-century
  German, but untrained it got 61% of Kurrent characters wrong. Training the language model
  alone halved that; training the vision tower cut it by more than two thirds.
- **Untrained, the model cannot read Syriac at all:** it answers in Arabic script (CER above
  1). 2,500 lines from one manuscript brought it to 0.14.

## Should the default train the whole vision tower?

The repo's default used to train the language model and only the MLP layers of the vision
tower (`preset:language+vision_mlp`). The table above suggests training the whole tower
(`preset:language+vision`) is a little better. One run per setting can't show a difference
this small, so we repeated both with two more seeds (a different 2,500-line sample and
training order) and fixed the rule for changing the default before seeing the results:
change it only if the whole tower wins by more than the spread between seeds on at least
3 of the 4 line sets, and is no worse than that spread on any page set.

**Lines: mean of 3 seeds (range)**

| Cell | Vision MLP only (earlier default) | Whole vision tower | Clear difference? |
|---|---|---|---|
| Medieval French | 0.102 (0.097–0.109) | 0.095 (0.091–0.097) | no: the ranges touch |
| Old Norse | 0.121 (0.119–0.123) | 0.115 (0.113–0.117) | yes |
| German Kurrent | 0.147 (0.144–0.150) | 0.136 (0.131–0.139) | yes |
| Syriac | 0.149 (0.148–0.149) | 0.144 (0.143–0.145) | yes |
| Syriac, another manuscript | 0.455 (0.446–0.461) | 0.447 (0.441–0.453) | no |

The whole tower was better on every set, by 3–8%, and clearly so on three of four. It
costs almost nothing: 6% more trainable parameters (51 M instead of 48 M), the same training
time within a few percent, and at most about 1 GB more GPU memory.

**Pages** (one seed, except Spanish handwriting: 3 seeds, listed in order)

| Page set | Vision MLP only: CER (median) | Whole tower: CER (median) | Pages that ran away |
|---|---|---|---|
| Dutch archives, 500 pages | 0.496 (0.180) | 0.251 (0.175) | 4 → 0 |
| English print, 50 pages | 0.616 (0.020) | 0.634 (0.020) | 8 → 10 |
| Icelandic print, 179 pages | 0.008 | 0.007 | none |
| Spanish handwriting, 100 pages | 0.678, 0.772, 0.713 (0.33, 0.34, 0.33) | 0.848, 0.790, 0.680 (0.52, 0.34, 0.32) | 20, 22, 21 → 27, 22, 18 |

On pages, the differences come from pages where the model starts repeating itself and
does not stop, and how many do so varies from run to run. The first Spanish run with the
whole tower looked clearly worse; the next two were the same as the earlier default, and
the spread between seeds (0.68 to 0.77 for the earlier default alone) is larger than the
difference between the settings. Leaving out the runaway pages, the two settings read
the same.

**Other data sizes and another model** (medieval French lines, 2 seeds each, listed in order)

| Model, training lines | Vision MLP only | Whole tower |
|---|---|---|
| Qwen3-VL-8B, 250 | 0.215, 0.241 | 0.209, 0.222 |
| Qwen3-VL-8B, 2,500 (from the table above, 3 seeds) | 0.099, 0.109, 0.097 | 0.091, 0.096, 0.097 |
| Qwen3-VL-8B, 10,000 | 0.063, 0.065 | 0.061, 0.059 |
| Qwen2.5-VL-3B, 2,500 | 0.096, 0.098 | 0.092, 0.095 |

The whole tower was as good or better in every pair, with little data, with a lot, and on
an older, smaller model; the gain stays small (2–6%). It cost the same training time
within 4% and no extra GPU memory in these runs.

**Verdict: the example configs now train the whole vision tower** (`target_modules:
preset:language+vision`). It was better on every line set, clearly so on three of four,
and no worse on pages, for almost no extra cost. If you trained with the earlier default,
there is no need to retrain: the difference is a few percent.

## Reproduce it

The runner is
[`experiments/case_c.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/case_c.py);
results are in
[`experiments/case_c_results.csv`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/case_c_results.csv).
The page runs are
[`experiments/vision_default.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/vision_default.py)
([results](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/vision_default_results.csv)).
