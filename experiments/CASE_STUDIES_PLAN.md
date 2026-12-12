# Case-study experiments: plan

Status: **draft, nothing downloaded or submitted.** Written 2026-12-09.

Three case studies cover the questions researchers ask most often:

| | Case study | Question it answers |
|---|---|---|
| A | Saga-period Icelandic / Old Norse | My language and script are close to what the model knows, but there is little ground truth. How far can a small amount of data go? |
| B | One Dutch archive, building on CHURRO's Dutch | A general model already knows my language. How much of my archive do I need to transcribe to specialise it, and which model should I start from? |
| C | A language or script the model has not seen | Can the model learn it at all? Is the bottleneck in what it sees (the vision tower) or what it can write (the language model)? |

A fourth, smaller experiment (S) tests whether **model size** matters,
something the learning curves have not looked at. It runs first, because it
decides which base model the case studies use.

**Every case study has a handwritten (HTR) track and a typed (OCR) track.**
Our measured curves show the two behave very differently:
- English print: 0.044 untuned, 0.011 after training.
- Spanish handwriting: 0.49 untuned, 0.24 after 1,000 pages.

A case study that covers only one would mislead half its readers.

Every number below labelled "measured" comes from the learning-curve runs
(`experiments/results.csv`, docs/guidance/how-much-data.md). Numbers labelled
"expected" are hypotheses to test.

---

## Shared groundwork (facts checked before writing this plan)

**LoRA reaches both towers, but not evenly.** Our default `target_modules`
list (q/k/v/o/gate/up/down_proj) matches 252 Linear layers in the language
model. In the vision tower it matches only 96, all MLP layers: the tower's
attention layers are named `attn.qkv` and `attn.proj`, so they are never
adapted. `train.py` passes `target_modules` straight to PEFT, which takes a
regex, so a tower ablation needs only a config change:

```yaml
# vision tower only (160 layers: attention + MLP in all 32 blocks)
target_modules: '.*visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(gate_proj|up_proj|down_proj))'
# language model only (252 layers)
target_modules: '.*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)'
# both, full vision tower: join the two patterns with |
```

The vision–language projector (`visual.merger.mlp.0`, `.2`) can be added as a
fourth arm.

**Tokenizer cost by language (Qwen2.5; characters per token):**

| Text | chars/token |
|---|---|
| Spanish, 16th c. | 3.22 |
| Old Norse, normalised | 2.59 |
| Modern Icelandic | 2.38 |
| Old Norse, diplomatic with MUFI characters | 1.69 |
| Syriac | 1.00 |
| Coptic | 0.58 |

þ ð æ ǫ ø ꝥ ꝛ ſ are single tokens, so Old Norse letters are in the vocabulary.
Combining abbreviation marks (macron, ̾) and ꝰ cost 2 tokens each.

Consequences:
- Diplomatic Old Norse produces about 2× as many tokens as Spanish for the
  same page.
- Coptic produces about 5.5× as many.
- `max_new_tokens` and training sequence length must scale with these ratios.
  Otherwise pages are cut off, and a cut-off page looks like a loop to the
  checker.

**What CHURRO-DS contains:**
- Icelandic, Old Norse, Syriac, Coptic: no pages.
- Norwegian handwriting: 381 train pages.
- German: 2,298 handwriting and 20,964 print train pages.
- Dutch: see Case B.

**Measured anchors from our runs:**

| Run | Measured result |
|---|---|
| Medieval French/Latin lines (CREMMA), corpus CER | 0.53 untuned → 0.20 at 250 lines, 0.13 at 1k, 0.08 at 5k, 0.065 at 10k |
| Spanish handwriting pages, median CER | 0.49 untuned → 0.35 at 100 pages, 0.24 at 1k. CHURRO-3B: 0.17 untuned, still 0.17 after +100 pages |
| Training speed | about 1.8 s per page per epoch; about 0.26 s per line per epoch (budget with 0.32) |

### Repo changes the case studies need

| # | Change | Needed for | Size |
|---|---|---|---|
| R1 | `analysis.py`: CER per character class (base letters / language-specific letters such as þðæǫø / abbreviation & MUFI marks / digits / punctuation), plus a **real-word error rate**: the share of word errors where the model wrote a different valid word or a normalised spelling | A, B, C | small |
| R2 | Record trainable parameters per tower in each run's summary | C | tiny |
| R3 | `probe.py`: teacher-forced loss on the test transcriptions with the real image vs a blank image of the same size. The gap measures how much the model reads versus guesses from its language prior | C (also A) | small |
| R4 | Grouped splits in `data.py`: split by document/volume/scribe instead of by random page, so test hands are unseen | B, A | small |
| R5 | Text-only LoRA training on target-language text (language model only, no images) as an optional first stage | C, A | medium |
| R6 | Menota/Emroon TEI + handrit.is importer: split TEI at `<pb/>`/`<lb/>`, fetch the page image named in handrit's TEI, write page-level pairs | A (stage 2 only) | medium–large |

| R7 | Pass `enable_thinking: false` (via a `chat_template_kwargs` config key) in `common.py` and `predict.py`. Qwen3.8 and Qwen4 templates otherwise "think" before answering; `verify.py` already does this | S | tiny |
| R8 | LoRA targets and image size per architecture: module names differ between Qwen2.5-VL and the Qwen3 family. Images are fixed by pixel count so the visual input is comparable (patch 16 vs 14) | S | small |
| R9 | `synth_print.py`: render text in period typefaces (Antiqua, Fraktur) into page and line images with exact ground truth | A typed track, C typed cell | small–medium |

R1–R4 and R7–R8 are worth doing before any GPU time. R5, R6 and R9 are only
needed for specific arms.

---

## Experiment S: does model size matter?

### Question

Our learning curves all use Qwen2.5-VL-3B (plus CHURRO-3B, a fine-tune of
it). The question for researchers:

> Does a larger or newer model, with the same small amount of my data, beat
> the 3B model trained on 10× more data? What does it cost to train and to
> run over a whole collection?

### Models (checked on Hugging Face 2026-12-09: all Apache-2.0, not gated, take images, supported by our transformers 5.27)

| Model | Architecture | Parameters | Fits on |
|---|---|---|---|
| Qwen/Qwen2.5-VL-3B-Instruct (baseline, already measured) | dense; 32-block vision tower, patch 14 | 3.8B | 1× A100 |
| Qwen/Qwen3-VL-8B-Instruct | dense, `qwen3_vl`; 27-block vision tower, patch 16 | 8.8B | 1× A100 80 GB, bf16 |
| Qwen/Qwen3.8-27B | dense, `qwen3_5`, hybrid linear/full attention; 64 layers | 27.8B (about 56 GB bf16) | prediction: 1× A100 80 GB, bf16. Training: 4-bit QLoRA on 1× 80 GB |
| Qwen/Qwen4-35B-A3B | MoE, `qwen4_moe`, 256 experts with 8 active per token; about 3B active | **56.8B stored** (about 114 GB bf16; the name undercounts) | prediction: **2× A100 80 GB** (`device_map: auto`, already supported). Training: see the caveat below |

**This is not a pure size comparison.** The models also differ in:
- generation (2.5 vs 3 vs 3.8 vs 4);
- vision tower (patch size and depth);
- tokenizer (152k vs 248k vocabulary).

The result answers "should I use a bigger, newer model?", which is what
users ask, not "does parameter count alone matter?". The cleanest
size-only comparison is 8B vs 27B, whose vision towers have the same shape.
For a true within-family curve, Qwen3-VL-2B could be added as an optional
fifth model; only its metadata is in our cache.

### Design: reuse the existing test sets and splits exactly

| Task | Test set (already used) | Zero-shot | Fine-tune |
|---|---|---|---|
| Spanish handwriting pages (HTR) | 60 pages | yes | **100 pages** (3B measured: 0.37 median CER; 1k pages: 0.24) |
| English print pages (typed OCR) | 60 pages | yes | **50 pages** (3B measured: 0.028; CHURRO-3B zero-shot: 0.009) |
| Medieval lines, CREMMA (HTR) | 836 lines | yes | **1,000 lines** (3B measured: 0.105 median CER) |

**Kept the same across all models:**
- LoRA r16/α32 on the language model's attention and MLP plus the full
  vision tower, using a per-architecture regex (R8);
- learning rate 1e-4, 3 epochs, seed 1;
- the same prompt, thinking disabled (R7), and the same
  `max_new_tokens`;
- the same loop guard, and the same `retry_loops` setting as the 3B runs.

**Recorded for each run:**
- median and corpus CER;
- loops and cut-offs;
- training minutes and peak memory;
- seconds per page at prediction time;
- **GPU-hours per 10,000 pages transcribed**, the number an archive needs
  for planning.

**Caveat for Qwen4-35B-A3B training.** In transformers, MoE experts are
usually stored as fused 3-D parameters, not `nn.Linear` layers. As a result:
- `bitsandbytes` 4-bit does not quantise them, so most of the 114 GB stays in
  bf16;
- name-based LoRA targets miss them, which would mean attention-only LoRA,
  or PEFT `target_parameters` for the experts.

A 20-minute smoke test decides whether this model is fine-tuned or tested
zero-shot only. Until then, plan for zero-shot only.

The 27B is trained with 4-bit QLoRA while the others use bf16 LoRA. This
confound is stated in the write-up.

### Expected results (hypotheses)

- **Typed print, zero-shot:** all three newer models are close to CHURRO-3B
  (about 0.01). There is little room left for size to matter; the cost
  difference is what matters.
- **Spanish handwriting, zero-shot:**
  - the newer models clearly beat 3B's 0.49, perhaps 0.25–0.35;
  - this is the most likely place for size to show;
  - whether any reaches CHURRO-3B's 0.17 (specialised but small) is the
    interesting comparison.
- **Spanish handwriting, after 100 pages:** the 8B/27B may match what the
  3B needs 1,000 pages for (0.24). If so, the practical advice becomes
  "transcribe less, use a bigger model", at a cost per page that has to be
  quantified.
- **Medieval lines (CREMMA):**
  - zero-shot stays poor for every model, because expanding abbreviations
    is a transcription convention, not a capacity problem;
  - after 1,000 lines the gap between models is small.
- **Loops:** larger models loop less.
- **MoE:** prediction speed close to the 8B (about 3B active), but it needs
  2 GPUs.

### Cost

Measured prediction speed for the 3B is 10–27 s per page. Estimates:
- 8B: about 2–3× the 3B.
- 27B: about 6–10×.
- MoE: about 2–4× wall-clock, on 2 GPUs.

| Step | A100-hours (estimate) |
|---|---|
| Zero-shot: 3 models × 3 tasks | 8–12 |
| Fine-tune 8B (3 tasks) + predictions | 3–4 |
| Fine-tune 27B QLoRA (3 tasks) + predictions | 10–14 |
| Qwen4-35B-A3B fine-tune, if the smoke test passes | 6–10 |
| **Total** | **about 20–30**; zero-shot plus the 8B alone: about 12 |

**Downloads (vis node):**

| Model | Size |
|---|---|
| Qwen3-VL-8B | about 18 GB |
| Qwen3.8-27B | about 56 GB |
| Qwen4-35B-A3B | about 114 GB |
| **Total** | **about 190 GB** |

/scratch/gpfs has 1.1 TB free and is 79% used. A different model,
Qwen3.6-27B (52 GB), is already in the cache and is not part of this plan.

### S-API: frontier models via the Princeton AI Sandbox (no fine-tuning)

This arm answers one question: would a researcher be better off sending
pages to a frontier model instead of training their own? It runs from the
vis node, the place the Della guide names for API clients; no GPU or Slurm
is needed.

**Access, checked 2026-12-09:**
- Portkey client with the key in `.env`. `.env` is now git-ignored and
  `chmod 600`.
- All three models answer a test prompt.

| Model | Notes |
|---|---|
| `claude-opus-5-5` | no reasoning by default |
| `gpt-6.2-sol` | takes `max_completion_tokens`, not `max_tokens` |
| `gemini-3.1-pro-preview` | reasons by default (116 output tokens to say "ok"), so reasoning effort is set low and counted. A preview model, so results may not reproduce later |

**Design:** the same three test sets as above. CREMMA is subsampled to 200
of its 836 lines to keep the number of requests down.

| Condition | What is sent |
|---|---|
| Zero-shot | the same prompt as the open models, with the image resized as in the configs |
| Few-shot (k=3) | 3 image + transcription pairs from the train split, then the test image |

Few-shot is the API counterpart of fine-tuning: it shows the model the
transcription conventions. Examples include expanding abbreviations or not,
and keeping line breaks or long s.

**What is kept the same:**
- `api_predict.py` (new, small) writes the same predictions JSONL as
  `predict.py`. Scoring, loop and cut-off counts and the checker therefore
  run unchanged.
- It resumes from where it stopped, retries with backoff, sends 4 requests
  at a time, and never logs the key.

**Recorded for each run:**
- CER;
- empty answers and refusals;
- input, output and reasoning tokens;
- latency;
- **cost per 10,000 pages**, from the token counts and list prices.

**Request volume:** about 1,700 requests (3 models × 2 conditions × 280
items) and about 5M tokens.

**Data rule for the write-up.** These test sets are openly licensed, so
sending them to an API is fine. For a researcher's own archive, the case
study must say to check the material's rights and the Sandbox's data terms
first. It must also note that the model behind an API can change without
notice, unlike a fine-tuned checkpoint stored on disk.

**Expected results:**

| Task | Expected |
|---|---|
| Typed print | about 0.01 CER or better: as good as CHURRO-3B, at a per-page cost |
| Spanish handwriting | the strongest zero-shot results, possibly better than CHURRO-3B (0.17), and better than our 3B trained on 1,000 pages (0.24). This is where frontier models are most likely to "win" |
| Medieval lines (CREMMA) | weaker zero-shot, because these models expand and normalise abbreviations; few-shot narrows the gap. A fine-tuned 3B with 1,000 lines (0.105) may still win, because conventions matter more than reading ability here |
| Typical failures | modernised spellings, which the real-word error measure (R1) catches; skipped or summarised passages on dense pages |

Running the case-study test sets through the same models (Icelandic,
Dutch archive, Kurrent/Syriac) adds only a few hundred requests each. It is
the most informative frontier comparison: the closer the material is to
what was rare in their training data, the more a fine-tuned local model
should gain.

### Results, stage 1 (run 2026-12-09; full table: `experiments/size_results.csv`)

All results are median CER on the same items: Spanish handwriting 60 pages,
English print 60 pages, medieval lines 200 of the CREMMA test lines.
"Failed" counts loops, cut-offs, empty answers and refusals. Single seed;
the API with-examples (k=3) runs used 30 pages per page task.

| | Spanish HW | failed | English print | failed | Medieval lines |
|---|---|---|---|---|---|
| Qwen2.5-VL-3B, untrained / +train* | 0.49 / 0.37 | 13 / 12 | 0.044 / 0.028 | 11 / 12 | 0.31 / **0.103** |
| CHURRO-3B, untrained | 0.17 | 5 | **0.009** | 12 | — |
| Qwen3-VL-8B, untrained / +train* | 0.335 / 0.325 | 15 / 20 | 0.030 / 0.020 | 13 / 12 | 0.28 / **0.108** |
| Qwen3.8-27B, untrained | 0.40 | 18 | 0.033 | 11 | 0.29 |
| Qwen4-35B-A3B, untrained | 0.37 | 11 | 0.034 | 13 | 0.36 |
| Claude Opus 5.5, k=0 / k=3 | 0.163 / 0.147 | 1 / 0 | 0.024 / **0.009** | 1 / 0 | 0.111 / **0.103** |
| Gemini 3.1 Pro, k=0 / k=3 | 0.143 / **0.139** | 0 / 1 | 0.037 / 0.031 | **13** / 7 (refusals) | 0.158 / 0.133 |
| GPT-6.2, k=0 / k=3 | **0.140** / 0.142 | 0 / 0 | 0.033 / 0.025 | 0 / 0 | 0.171 / 0.158 |

\* +train means 100 Spanish pages, 50 print pages, or 1,000 lines.

**Reading:**

- **Size alone buys little among open models.**
  - The 8B beats the 3B untrained (Spanish 0.335 vs 0.49).
  - The 27B and the 35B MoE are no better than the 8B, and 4–5× slower:
    52–81 s per page vs 15 s.
  - After training, 8B ≈ 3B (lines 0.108 vs 0.103; print 0.020 vs 0.028).
  - Specialisation beats size: CHURRO-3B outperforms every general open
    model up to 35B on Spanish handwriting and on print.
- **Loops are the main local weakness.** 11–20 of 60 pages fail for every
  open model (loops on long pages). The frontier models fail on 0–1 of 60,
  except Gemini's refusals.
- **Frontier models win clearly on Spanish handwriting** with no training:
  0.14–0.16 vs CHURRO-3B's 0.17 and the 3B trained on 1,000 pages (0.24).
- **On medieval lines, only Claude matches models trained on 1,000 lines**
  (0.103–0.111). Gemini and GPT do not, even with examples.
- **Print: Claude with 3 examples = CHURRO-3B (0.009).**
  - Gemini refused 12 of 60 public-domain 19th-century print pages as
    "recitation" of copyrighted text.
- **Examples in the prompt (k=3) help with conventions:** medieval lines and
  print. They do little for Spanish handwriting.

**Caveats:**
- The API models got a system line ("Output only the transcription"); the
  local models did not. Untrained Qwen4 and the 3B sometimes describe the
  line instead of transcribing it.
- Corpus CER on long print pages isn't comparable: local models stop at
  2,048 tokens, while API models can write the whole page.
- `retry_loops` was off for all local runs, as in the 3B baselines.

**Cost:**
- Stage 1 used 10.5 A100-hours.
- The API runs used about 4.2M input and 0.8M output tokens, including the
  redo of capped pages.

**Decision for stage 2:**
- Training the 27B is not worth its 10–14 A100-hours: it is no better than
  the 8B untrained and 4× slower.
- Recommended for cases A–C:
  - Qwen3-VL-8B as the general base model (better untrained, trains as fast
    as the 3B);
  - CHURRO-3B wherever CHURRO covers the language;
  - Claude, GPT and Gemini (k=0 and k=3) as reference points on each
    case-study test set, a few hundred requests each.

### How S feeds the case studies

If the 8B is clearly better per GPU-hour, cases A–C use it as the base model
(LoRA regexes adjusted), with the 3B kept as one comparison arm. If not,
they stay on the 3B as planned.

---

## Case A: Saga-period Icelandic (Old Norse)

### Data (verified 2026-12-09, nothing downloaded)

| Source | What it is | Licence | Use |
|---|---|---|---|
| **Bifrost** (Kapitan & Vidal-Gorène, DH2025), zenodo 15366896 | JPG + ALTO XML, 776 MB. Train: selected leaves from 2 Old Norse manuscripts. Test: 4 manuscripts. Line counts not given | CC BY 4.0 | **Main dataset.** Loads with our `xml` source as-is |
| OICEN-HTR v0.2, zenodo 15389282 | Ground truth for AM 519 a 4to, AM 242 fol, part of AM 132 fol. **No images:** they must come from handrit.is | CC BY-SA 4.0 | Extra training data once images are fetched |
| Menota | About 100 texts, over 2 million words, mostly diplomatic, with `<pb/>` and `<lb/>` per line | Open CC (varies per text) | Large-scale data via R6 or eScriptorium's Align |
| handrit.is TEI (GitHub Handrit/Manuscripts) | Per-page JPG URLs (about 4500×6300 px) | Image licence **not yet verified** | Image source for OICEN/Menota |
| IcePaHC, saga corpora | Normalised text, no images | — | Text-only language stage (R5) |

**External reference points (other systems, not directly comparable):**
- OICEN v1.0 (Kraken, about 20 manuscripts): about 5.8% CER on manuscripts it
  was trained on, 12–19% on unseen manuscripts.
- AM 305 fol (Kraken): 2.6% CER.
- Transkribus AM 519 a 4to model: 5.2% CER.

**Transcription level is a design decision, not a detail.**
- Diplomatic transcription keeps abbreviations and letter forms; normalised
  spelling expands and standardises them.
- Diplomatic is what HTR ground truth usually is, and costs 1.5× more tokens.
- A language model's prior pulls toward normalised and modern spellings
  (e.g. writing *ok* for *oc*, *d* for *ð*). The design measures this drift.

### Arms

| Arm | Setup | What it shows |
|---|---|---|
| A0 | Qwen2.5-VL-3B and CHURRO-3B zero-shot on the Bifrost test set (lines) | Starting point. Expected 0.6–0.8 CER: abbreviations are absent, and the model writes modern Icelandic or Norwegian |
| A1 | Learning curve on Bifrost train lines: 250 / 1k / 2.5k / all. Test on the 4 unseen test manuscripts | The headline curve for the case study |
| A2 | A1 at the best size, started from a CREMMA-trained adapter (medieval Latin-script abbreviation system) instead of the base model | Do medieval abbreviation skills transfer between languages? |
| A3 | A1 at the best size, LoRA restricted to the vision tower / the language model / both | Feeds Case C: is Old Norse a script problem or a language problem? |
| A4 (optional, R5) | Language-model LoRA on IcePaHC/saga text first, then A1 at 250 and 1k lines | Does a language-only stage cut the amount of image data needed? |
| A5 (stage 2, R6) | Add OICEN/Menota pages aligned to handrit images | Whether tens of thousands of lines close the gap to the Kraken models |

### Typed (OCR) track for Icelandic

The arms above are **HTR**: Bifrost is medieval manuscripts.

No openly licensed, human-corrected typed ground truth for Icelandic or Old
Norse was found (searched 2026-12-09).

| Source | What it is | Caveat | Use |
|---|---|---|---|
| [transcription-depot](https://github.com/thorkellmani/transcription-depot) | Full transcriptions of two printed books, *Grasnytjar* (1783) and *Lækningabók* (1834). Text and data CC0; scans from Bækur.is | Page alignment unchecked; scan reuse terms not verified | Real typed **test** set (early modern Icelandic print) |
| [Sigurdur/timarit-ocr](https://huggingface.co/datasets/Sigurdur/timarit-ocr) | Timarit.is page images with OCR output, Apache-2.0, 1k–10k samples | Labels are machine OCR (dots.ocr), **not** ground truth | Silver-label training arm: does training on another model's OCR help or copy its errors? |
| Synthetic print (R9) | Normalised saga text (Menota/IcePaHC) rendered in period Antiqua and Fraktur typefaces | Clean images, so optimistic | Saga-period **language** in typed form, with exact ground truth |
| Hand-corrected pages | about 30 pages of a 19th-century printed saga edition from Bækur.is, corrected by us | Bækur.is reuse terms to check | Real saga-text typed test set |

Typed arms:

| Arm | What it does |
|---|---|
| T0 | Zero-shot on the real typed test pages |
| T1 | Train on 500 / 2,000 synthetic pages, test on real pages (how far synthetic data transfers) |
| T2 | Train on timarit silver labels, test on real pages |

Expected:
- Zero-shot typed CER around 0.03–0.08. The letters are familiar; errors
  come from þ/ð/æ and from long-s/Fraktur forms in 18th-century print.
- After T1, close to the English print figure (about 0.01–0.02) on
  Antiqua. Fraktur stays harder.

Cost: about 3–4 A100-hours.

### Results, phase 1: Bifrost lines (run 2026-12-09; `experiments/icelandic_results.csv`)

**Data:** Bifrost is smaller than planned.

| Split | Manuscripts | Pages | Lines |
|---|---|---|---|
| Train | AM 242, AM 334 | 8 | 423 |
| Test, in-domain | same two | 4 | 212 |
| Test, out-of-domain | AM 132, AM 519 | 4 | 237 |

- The transcription is strictly diplomatic, with MUFI characters (ꝼ ꝛ ⁊ ʀ ɴ),
  combining abbreviation marks and private-use code points.
- The learning curve therefore covers 100, 200 and 423 lines, all with
  Qwen3-VL-8B. Runner: `experiments/icelandic.py`.
- Cost: 5.3 A100-hours plus about 4.6M Sandbox tokens.

**Results (CER on all 449 lines; in = in-domain, out = out-of-domain;
special = error rate on MUFI characters):**

| | CER | in | out | special | marks |
|---|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.425 | 0.42 | 0.43 | 1.00 | 1.00 |
| Qwen2.5-VL-3B / CHURRO-3B, untrained | 0.64 / 0.59 | | | 1.00 | 1.00 |
| 8B + 100 lines (3 seeds) | 0.46–0.50 | | | 0.99 | 0.78 |
| 8B + 200 lines (3 seeds) | 0.28 ± 0.003 | 0.26 | 0.31 | 0.67 | 0.58 |
| 8B + 423 lines, 3 epochs | 0.192 | 0.148 | 0.235 | 0.37 | 0.36 |
| **8B + 423 lines, 6 epochs** | **0.156** | **0.097** | **0.213** | **0.21** | **0.26** |
| 8B + 423 lines, 8 epochs | 0.152 | 0.094 | 0.208 | 0.20 | |
| 8B + 423 lines, 10 epochs | 0.144 | 0.086 | 0.200 | 0.19 | |
| 8B + 423 lines + OICEN AM 519 (2,363 lines, char_map), 3 epochs | 0.120 | 0.087 | 0.152 (AM132 0.211, AM519 0.081) | 0.18 | 75 min train; AM519 no longer unseen |
| 8B + 1,000 CREMMA lines only | 0.402 | 0.40 | 0.40 | 1.00 | 0.97 |
| 8B + 1,000 CREMMA + 423 Bifrost lines, 3 epochs | 0.166 | 0.110 | 0.221 | 0.28 | 0.27 |
| Claude / Gemini / GPT, no examples | 0.30 / 0.34 / 0.35 | | | 0.85–0.99 | 0.94–1.00 |
| Claude / Gemini / GPT, 3 example lines | 0.225 / 0.226 / 0.226 | 0.21–0.22 | 0.23–0.24 | 0.69–0.76 | 0.49–0.65 |

**Reading:**

- **423 transcribed lines beat every frontier model:** 0.156 vs 0.225, and
  far fewer errors on special characters (0.21 vs about 0.7).
  - Even on the two manuscripts never trained on (out-of-domain), the
    fine-tuned model is better: 0.213 vs 0.23–0.24.
  - Diplomatic conventions are what fine-tuning teaches, and what 3 prompt
    examples cannot.
- **100 lines is too few. It makes things worse** (0.46–0.50, against 0.425
  untrained): the model starts to imitate the conventions without being able
  to read them.
  - 200 lines is already better than the frontier models with no examples.
  - The three seeds at 200 lines agree within 0.003.
- **With little data, use more epochs.** 6 epochs instead of 3 cut CER from
  0.192 to 0.156, and special-character errors from 0.37 to 0.21.
  Gains shrink after that: 8 epochs 0.152, 10 epochs 0.144 (84 and 105
  minutes of training on one A100).
- **Medieval French lines help a little, but only alongside Old Norse
  lines.** CREMMA alone teaches none of the Old Norse letters (0.40). Added
  to the 423 Bifrost lines, it gives 0.166 vs 0.192 at 3 epochs, about what
  3 extra epochs give.
- **The curve is still falling steeply.**
  - Compared with the Kraken models published for Old Norse: OICEN reports
    about 5.8% CER on manuscripts it was trained on and 12–19% on unseen
    ones, from about 20 manuscripts.
  - We get 9.7% / 21% from 8 pages.
  - More data (OICEN + handrit.is images, phase 2) should close much of the
    out-of-domain gap.
- **Untrained, the open models know no Old Norse letters.** The 8B reads þ
  as p and ꝼ as f or s, and gets 94% of þ/ð/æ wrong. Frontier models know þ
  and ð (37–43% error) but not MUFI forms.

**Next for case A:**
1. **Phase 2 (more data):**
   - OICEN-HTR v0.2 ground truth (CC BY-SA, about 43k lines, AM 519 /
     AM 242 / AM 132), aligned with page images from handrit.is.
   - Needs: the handrit.is image reuse terms (not yet verified), and an
     importer (R6). Its ALTO may reference handrit image files directly.
   - Keep AM 132 and AM 519 out of training to preserve the out-of-domain
     test.
2. **8 and 10 epochs on 423 lines:** cheap, and shows where the epoch gain
   stops.
3. **Typed track:**
   - real test pages from transcription-depot (CC0, 1783 and 1834 printed
     books);
   - synthetic printed pages (R9).

### Expected results

- **Learning curve shape:** similar to CREMMA, shifted up by the unfamiliar
  abbreviations. Roughly 0.25–0.35 CER at 250 lines, 0.12–0.18 at 2.5k.
- **Ceiling:** set by having only 2 training manuscripts tested on 4 unseen
  ones. Expect a plateau near **0.10–0.15 CER**. That is in line with
  OICEN's 12–19% on unseen manuscripts, not its in-domain 5.8%.
- **Error mix:** R1 should show errors concentrated in abbreviation marks
  and in ð/d and ǫ/o. Real-word errors should start high (normalisation
  drift) and fall with data.
- **A2:** small gain at 250 lines, about none by 2.5k.
- **A3:** most of the gain comes from the language side. The letters are
  already in the vocabulary and the script is Latin, so the vision tower
  needs little change. Vision-only should help mainly with abbreviation
  marks.

### Cost
- Lines at 0.32 s per line per epoch × 3 epochs: 2.5k lines ≈ 40 min;
  10k lines ≈ 2.7 h.
- A0–A3 ≈ **8–12 A100-hours.** A4 adds about 2. A5 depends on the size R6
  produces.

---

## Case B: one Dutch archive, building on CHURRO's Dutch

### Data

CHURRO-DS Dutch training pages:

| Collection | Type | Train pages |
|---|---|---|
| arletta | handwriting, 1613–1950 | 1,016 |
| voc | handwriting | 1,947 |
| scribble | handwriting | 181 |
| faithful | handwriting | 36 |
| clarysse | handwriting | 22 |
| impact | print | 2,546 |
| entangled | print | 369 |

**Target archive.** The test archive must be one CHURRO has not seen.

| Archive (HTR-United) | Pages | Licence | Role |
|---|---|---|---|
| **Staten-Generaal 1.01.02**, 1576–1796, zenodo 19551834 | 905 | CC BY 4.0 | **Proposed target archive.** A distinct institution and period, and the right size for a "one archive" study |
| Ministerie van Koloniën 2.10.01/02, 1814–1900, zenodo 19549948 | 2,773 | CC BY 4.0 | Second archive, used to measure how specialisation affects other material |

- **Overlap check before training:** the HTR-United VOC set and CHURRO's
  `voc` probably share a source. Staten-Generaal and Koloniën are recent
  (2026) records and probably do not, but this must be confirmed by checking
  image file names and transcriptions against the CHURRO index.
- **Test split:** hold out whole inventory numbers or volumes (R4), about
  100 pages. A random page split would put the same scribes in train and
  test and overstate results.

### Arms (training sizes from the archive: 25 / 50 / 100 / 250 / 500 pages)

| Arm | Start from | Training data | What it shows |
|---|---|---|---|
| B0 | Qwen2.5-VL-3B, CHURRO-3B | none (zero-shot) | What CHURRO's Dutch is worth on a new archive |
| B1 | CHURRO-3B | archive pages | Route C in the README: specialise the specialist |
| B2 | Qwen2.5-VL-3B | archive pages | Route A: archive only |
| B3 | Qwen2.5-VL-3B | archive pages + 1,000 CHURRO Dutch handwriting pages (`escriptorium_plus_churro.yaml`) | Route B: mix general and local data |
| B4 | best of B1–B3 | — | Tested on Koloniën and CHURRO's Dutch test pages: does specialising cost general ability? |

**B1 learning rate.** In the Spanish run, CHURRO-3B did not move with 100
extra pages. B1 should therefore also try a higher LoRA learning rate
(2e-4 and 5e-4) at 100 and 500 pages. Otherwise "CHURRO cannot be
specialised" and "the learning rate was too low" cannot be told apart.

**Archive-specific breakdown (via R1 + a small word list):**
- CER on proper names and place names
- CER on dates, numerals and currency amounts
- CER on archive-specific abbreviations (e.g. *d'*, *voorsz.*, *Ed. Mog.*)

These are the "regional particularities" a local model should win on. They
are often what the archive's users search for.

**Typed track.** Dutch print is in CHURRO (impact 2,546, entangled 369 and
gado 39 train pages). Archives also hold printed material: placards,
printed resolutions, forms with handwritten fill-ins. The typed arms are:
- all B0/B1 models tested on CHURRO's Dutch print test pages
  (about 22 pages, across impact, entangled and gado);
- if the target archive has printed volumes, a held-out set of them.

Forms that mix print and handwriting are the most realistic archival case.
Their CER is reported separately for the printed and handwritten lines
where the XML distinguishes them.

### Expected results

- **B0:** CHURRO-3B is clearly better than Qwen zero-shot on Dutch
  handwriting. By analogy with Spanish (0.17 vs 0.49), expect roughly
  0.15–0.25 vs 0.45–0.6 median CER.
- **B2 (Qwen, archive only):** needs a few hundred pages to catch up with
  CHURRO-3B zero-shot. The Spanish curve reached 0.24 only at 1k pages.
- **B3 (mixed data):** should start lower than B2 at small archive sizes;
  this is the main bet of route B.
- **B1 (CHURRO-3B + archive):**
  - Open question: the Spanish result suggests a flat curve. A positive
    result here would be the most useful finding for archives.
  - Gains, if any, should appear first in names and abbreviations, not in
    overall CER.
- **B4:** a small loss of general ability is expected, especially for B1
  and B2.

### Cost
- 500 pages × 3 epochs × 1.8 s ≈ 45 min. The CHURRO-3B arms are slower
  (budget 2.8 s per page).
- The B3 mixed arm at 1,500 pages ≈ 2–3 h.
- Predictions on 100 test pages with CHURRO-3B (`max_new_tokens` 4096)
  take about 20–30 min each.
- Total: 5 sizes × 3 arms + learning-rate arms + B4 ≈ **15–20
  A100-hours.** Can be cut to about 8 by dropping the 25- and 250-page
  sizes.

---

## Case C: a language or script the model has not seen

### Design: separate "unfamiliar script" from "unfamiliar language"

"A new language" mixes two problems:
- **Unfamiliar script:** the vision tower must learn new letter shapes.
- **Unfamiliar language:** the language model must learn spelling, words
  and grammar it has a weak prior for, and may need many tokens per
  character.

A 2×2 grid separates them. Each cell uses one dataset, the same training
size (about 2.5k lines, or the page equivalent) and the same four LoRA arms.

| | Familiar language | Unfamiliar language |
|---|---|---|
| **Familiar script** | Control: Spanish handwriting (already measured; re-run only the ablation arms) | Old Norse diplomatic (reuse A3) |
| **Unfamiliar script** | German Kurrent handwriting: Qwen reads Latin-script German but not Kurrent letter shapes. Source: an HTR-United Kurrent set (to pick) | Syriac: HTR-United has about 20.7k lines; not in CHURRO; 1.00 chars/token. Alternative with more tokens per character: Coptic, but neither catalogue has data for it |

Notes on the grid:
- **Typed version of the unfamiliar-script cell:** German **Fraktur**
  print. GT4HistOCR on Zenodo: about 313k lines, CC BY 4.0. The language is
  familiar and the typeface is not. Comparing it with Kurrent shows whether
  vision-tower adaptation matters as much for print as for handwriting.
  Expected: less, because Fraktur is regular and partly covered by CHURRO's
  German print.
- CHURRO-DS has 2,298 German handwriting pages. For the Kurrent cell, use
  **Qwen2.5-VL-3B, not CHURRO-3B**.
- "Unfamiliar" means unfamiliar to Qwen2.5-VL. Old Norse is only partly
  unfamiliar: its letters are in the vocabulary.

### Arms per cell

| Arm | LoRA targets | Trainable layers |
|---|---|---|
| V | vision tower only (regex above) | 160 |
| L | language model only | 252 |
| VL | both (full vision tower) | 412 |
| VL+M | both + vision–language projector | 412 + projector |

R2 records trainable parameter counts. The language arms have more
parameters, so results are compared both as is and per million trainable
parameters. Optionally, the ranks can be equalised.

### Ways to measure each tower's contribution (combine them; none is enough on its own)

1. **Ablation gains.** CER(V), CER(L), CER(VL) against zero-shot.
   - Unfamiliar script → V should recover most of VL's gain.
   - Unfamiliar language → L should.
   - Both unfamiliar → neither alone is enough, and VL is better than
     either.
2. **Image-reliance probe (R3).** Teacher-forced loss on the gold
   transcription with the real image vs a blank image.
   - A small gap means the model is writing from its language prior
     (hallucinating plausible text).
   - Training that improves reading should widen the gap.
   - The language-only arm can lower loss without widening it. This tells
     "it learned the language" apart from "it learned to read".
3. **Error-type split (R1).**
   - Visual confusions: similar letter shapes, e.g. Kurrent e/n, Syriac
     dalath/resh dots. These point to the vision side.
   - Real-word and normalisation errors point to the language prior.
   - Character-class CER shows which letters stay hard after each arm.
4. **Language-model fit without images.**
   - The base model's perplexity (per character, not per token) on the
     target-language transcriptions, before and after the L arm.
   - Optionally, the effect of a text-only stage (R5) on the image learning
     curve. If text-only training cuts the image data needed, the language
     model was a bottleneck.
5. **Tokenizer cost.** Characters per token (the table above) shows whether
   output length or cut-offs, rather than reading, limit results. Check
   `cut_off` in the prediction summaries.

### Expected results

| Cell | Expected result |
|---|---|
| Control (Spanish) | Gains spread across both towers; VL ≈ L |
| Kurrent | **V ≫ L.** L gives little until V has learned the letter shapes; the R3 gap widens mainly under V |
| Old Norse | **L ≥ V.** V helps with abbreviation marks |
| Syriac | **Neither alone is enough; VL clearly best.** Highest CER floor. Sequence length roughly 3× Spanish, so cut-offs must be checked |

What a researcher can take from this: for a script the model has never seen,
do not drop vision-tower LoRA. Our current default only partly adapts the
vision tower, so the case study would also decide whether the default should
become the full-vision-tower regex.

### Cost
- 4 cells × 4 arms × about 50 min (2.5k lines × 3 epochs) + predictions ≈
  **14–18 A100-hours**.
- The Old Norse row reuses A3.
- R3 and perplexity probes: under 10 min each.

---

## Budget, order and approvals

| Step | A100-hours | Needs approval for |
|---|---|---|
| R1–R4, R7–R8 (code only; tested on data we already have) | about 1 (smoke tests) | — |
| **S: model size** (zero-shot all models + 8B fine-tune; 27B/MoE fine-tunes after that) | 12 → 20–30 | Download about 190 GB of models |
| **S-API: frontier models** (vis node, no GPU) | 0 | About 1,700 Sandbox requests, about 5M tokens; Sandbox quota to check |
| Case A typed track | 3–4 | — (synthetic data; transcription-depot is small) |
| Case A, A0–A3 | 8–12 | Download Bifrost (776 MB) |
| Case B, cut-down (3 sizes, B0–B3 + learning rate) | about 8 | Download Staten-Generaal and Koloniën (sizes to check) |
| Case C, Kurrent + Syriac cells + control ablation | 14–18 | Download one Kurrent set and the Syriac lines |
| **Total** | **about 55–75** for everything (the last plan ran about 2× its estimate). The first stage (code + S zero-shot + 8B) is about 13 | |

**Proposed order:**
1. R1–R4, R7–R8.
2. S, zero-shot plus 8B fine-tunes. Decide on the 27B/MoE fine-tunes and
   the case-study base model from those results.
3. Case A (HTR + typed), which is quickest and answers part of Case C as
   well.
4. Case C.
5. Case B. Its learning-rate question for CHURRO-3B can run in parallel,
   since it needs only the archive download.

**Write-up:** each case study becomes a page under docs/case-studies/ with:
- its learning-curve figure
- its error-type table
- one paragraph of advice ("if your material looks like X, start from Y with
  Z pages")

**Open decisions:**
- Diplomatic or normalised targets for Old Norse? Proposed: diplomatic
  primary, normalised as one extra arm.
- Which Kurrent set to use?
- Whether R6 (the Menota/handrit importer) is worth building now, or only if
  A1's curve is still falling at full Bifrost size.

### Case B stage 1 results (2026-12-10)

56 scored test pages (60 minus 4 blank), 55 inventory numbers held out. Write-up:
docs/case-studies/dutch-archives.md. Raw: experiments/dutch_archive_results.csv.

| Run | CER | median | >0.5 | capped |
|---|---|---|---|---|
| 8B n0 | 0.671 | 0.299 | 18 | 10 |
| 8B n50 | 1.033 | 0.356 | 22 | 15 |
| 8B n100 | 0.995 | 0.286 | 21 | 13 |
| 8B n500 | 0.496 | 0.180 | 11 | 5 |
| 8B n100 + 1,000 CHURRO NL | 0.344 | 0.198 | 8 | 2 |
| CHURRO-3B n0 | 0.244 | 0.212 | 4 | 2 |
| CHURRO-3B n100 | 0.343 | 0.177 | 9 | 1 |
| CHURRO-3B n100, lr 5e-4 | 0.239 | 0.179 | 5 | 0 |
| CHURRO-3B n500 | 0.170 | 0.126 | 3 | 0 |

Incidents: split symlinks pointed at page/*.jpg (images are one folder up) — all
first-round jobs failed in seconds; mix run ignored per-source max_image_size and
timed out at 22% (92 s/step vs 12). Both fixed. 8B n50/n100 predictions need ~80 min
(loops), not 35. Case B used 15.7 GPU-h in all, 10.9 in completed jobs.

Stage 2 candidates: CHURRO-3B n500 lr 5e-4 (and n1000 = all 844 pages?), 8B mix
n50/n500, B4 transfer to Koloniën + CHURRO NL test, frontier models on the 56 pages
(CC BY 4.0, so API use is allowed).

Frontier models on the same 56 pages (api_predict.py, 4,096 tokens, k=3 from train):
GPT-6.2 0.128/0.116 CER, median 0.084/0.084; Claude Opus 5.5 0.163/0.152, median
0.104/0.099; Gemini 3.1 Pro 0.338/0.337, median 0.117/0.086 (4 dash/dot loops).
2.2M input + 0.3M output tokens. Frontier > CHURRO-3B n500 (median 0.126) on this material.

---

## Experiment V: should the default LoRA targets include the whole vision tower?

### Question
The default is `preset:language+vision_mlp` (306 layers: the language model and the MLP
layers of the vision tower). Case C found `preset:language+vision` (360 layers, adding the
vision tower's attention) best in every cell, but it was compared with the default only once
(Old Norse: 0.116 vs 0.120, which is within run-to-run noise). Should the default change, for
everything or only for some material?

### What we already know (Case C, 2026-12-11)
- Cost of full vision attention: +7.7M trainable parameters (51.3M vs 43.6M), +20-25%
  training time, +1 GB peak memory. Negligible on an 80 GB A100; on a 40 GB card still fine.
- Projector (`merger`): no gain. Not tested further.
- Run-to-run noise on lines: < 0.01 CER between subsets (learning curves). Differences of
  0.004 need repeated seeds to mean anything.

### Design: the two settings, head to head, on material we already have test sets for
Arms: **D** = `language+vision_mlp` (current default), **F** = `language+vision`.
Everything else fixed (r=16, alpha 32, lr 1e-4, 3 epochs; 8B unless stated).

| Phase | Material (existing test set) | Train size | Seeds | New runs | A100-h |
|---|---|---|---|---|---|
| V1 | Lines: CREMMA, Old Norse, Kurrent, Syriac (Case C cells) | 2,500 (Old Norse 2,786) | 3 per arm | D s1-s3 (Old Norse s2-s3), F s2-s3 | ~15 |
| V2 | Pages: Spanish handwriting (CHURRO, 60 pages), English print (60), Dutch States General (56), Icelandic Fraktur (42) | as in the earlier runs: 100 / 50 / 500 / 179 pages | 1 (D exists) | F x4 | ~5 |
| V3 | Data size: CREMMA lines | 250 and 10,000 | 2 per arm | 8 | ~4 |
| V4 | Another model: Qwen2.5-VL-3B on CREMMA lines | 2,500 | 2 per arm | 4 | ~1 |
| | **Total** | | | **~38 runs** | **~25** |

Seeds change both the training subset (`subset_seed`) and the training seed, so the spread
covers both sources of noise. Predictions for line cells take minutes; page predictions are
the expensive part of V2 (up to 80 min for the 8B).

### Measures
- CER and median CER on each cell's test set; character-class errors (`analysis.py`),
  especially special letters and abbreviation marks, which Case C suggests are visual.
- Mean and spread over seeds; the paired difference F - D per cell and seed.
- Transfer: the Syriac second-manuscript test (ÖNB) for both arms.
- Cost: trainable parameters, minutes, peak memory (from the training logs).

### Decision rule (fixed before running)
- **Change the default to `language+vision`** if F beats D by more than the seed spread in
  at least 3 of the 4 line cells, and is not worse by more than noise on any page cell.
- **Recommend it only for unfamiliar scripts** if the gain is clear on Kurrent and Syriac
  but not on CREMMA, Old Norse or the page cells.
- **Keep the default** otherwise, and say in the docs that full vision LoRA is an option
  costing about 20% more time.
- Report the result either way in docs/case-studies/vision-or-language.md and update
  docs/reference/config.md.

### Order
V1 first (cheapest per answer, and it decides most of the question), then V2. V3 and V4
only if V1 shows a real difference, to find out where it holds.

**Submitted 2026-12-11.** V1: `case_c.py submit --arm D --arm VL --seed 1 --seed 2 --seed 3`
(20 jobs, train + predict in one job via `experiments/train_predict.slurm`; VL seed 1 is the
Case C run). V2: `vision_default.py submit` (4 jobs; D = the original runs' predictions).
Collect with `case_c.py collect` (now has a `seed` column) and `vision_default.py collect`.

**Results (2026-12-11).** V1, mean of 3 seeds, D → F: control 0.102 → 0.095 (ranges touch),
oldnorse 0.121 → 0.115, kurrent 0.147 → 0.136, syriac 0.149 → 0.144, ÖNB 0.455 → 0.447.
F clearly better on 3 of 4 line cells; cost ≈ equal (51.3M vs 48.4M params, same time, ≤1.2 GB).
V2 (seed 1): Dutch 0.496 → 0.251 (loops 4 → 0), en_print 0.616 → 0.634, is-print 0.008 → 0.007,
es_handwriting 0.678 → 0.848 (loops 20 → 27; non-looping pages equal). es_handwriting is
outside the earlier seed range (0.63–0.70), so the rule is not met yet: D and F seeds 2–3
submitted for es_handwriting (`vision_default.py`, SEEDED). Default unchanged until then.
**es_handwriting seeds 2–3 (2026-12-12):** D 0.772, 0.713; F 0.790, 0.680 (loops D 22, 21;
F 22, 18). D mean 0.721 (0.678–0.772), F 0.773 (0.680–0.848): within seed spread. Rule met:
**default changed to `preset:language+vision`** in configs/*.yaml and find_data.py.
Experiment configs keep what they ran with.
**V3/V4 submitted 2026-12-12** (`vision_default.py lines submit`, 12 jobs, train + predict):
CREMMA control cell of case_c.py, D vs F, seeds 1–2; V3 = 8B at 250 and 10,000 lines,
V4 = Qwen2.5-VL-3B at 2,500 lines (presets: 348 vs 412 layers). 8B at 2,500 lines is V1.
Collect with `vision_default.py lines collect` → `experiments/vision_default_lines_results.csv`.
**V3/V4 results (2026-12-12):** D vs F CER, seeds 1, 2. 8B n250: 0.215, 0.241 vs 0.209, 0.222.
8B n10000: 0.063, 0.065 vs 0.061, 0.059. Qwen2.5-VL-3B n2500: 0.096, 0.098 vs 0.092, 0.095.
F ≤ D in all 6 pairs; cost equal (time within 4%, same peak memory). The new default stands.
