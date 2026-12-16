---
use_cases: [N4, N5, N6]
---

# Human rights case files: teaching a model your volunteers' conventions

The archive of the Grupo de Apoyo Mutuo (GAM), a Guatemalan organization of relatives of the
disappeared, holds case files from 1960 to 2010: printed forms filled in by hand or on a
typewriter, letters, testimony and newspaper cuttings. A selection is
[public at Haverford College](https://archivogam.haverford.edu/en/acceso/), where volunteers
also corrected machine transcriptions page by page. The project now transcribes the whole
archive with a large open model (Qwen3.6-27B) run on Della.

Two questions mattered here. Can a few hundred volunteer-corrected pages teach a smaller model
the volunteers' own conventions, such as how they mark the boxes on a form? And can a model a
third the size do as well as the 27B the project uses now?

**In short:** yes to both, from about 250 pages. Fine-tuned on 250–472 corrected pages,
Qwen3-VL-8B made fewer errors than the 27B on the same test pages (typical page 0.07 vs 0.09),
failed on fewer pages, and followed the volunteers' conventions instead of its prompt's.
100 pages was not enough. One problem in the volunteers' text, invisible to a reader, broke
the first round of training: check the training text, not only the pages. On the archive's
printed forms, training on 3,089 pages taught the 8B to read which options are marked
(73% of questions exactly right, from 31% untrained), while a small checking model sorted form
pages from the rest well but was a weak judge of transcription quality.

/// warning | Privacy
These records name victims, witnesses and relatives. Everything here was run on Della with
local models; no page went to an API. Training data, predictions and adapters stay in a
group-only folder outside this repository, and this page reports only totals. Any example
shown comes from the [8 public cases](https://archivogam.haverford.edu/en/acceso/), which were
kept out of training. See [Rights, privacy and publishing](../guidance/rights.md).
///

## Data and setup

- **Pages:** 956 pages have a volunteer transcription. We kept 677: those the project's
  database marks as usable (not a raw OCR dump, at least 70% of the machine text's length),
  not duplicate images, with at least 50 characters.
- **Split by folder**, so no case file has pages on both sides:
  - **test:** 165 pages from 37 folders, including all 60 usable pages of the 8 public
    cases. Pages the volunteers had not finished were left out of the test set.
  - **training:** 472 pages from 109 folders; **evaluation during training:** 40 pages.
- **Models:** Qwen3-VL-8B untrained, and fine-tuned on 100, 250 or all 472 pages (LoRA r=16,
  3 epochs, learning rate 1e-4, images at most 1,536 px; one run at 2,048 px). The 27B
  transcriptions are the ones the project already has: Qwen3.6-27B, untrained, with its own
  prompt, at 2,048 px and with up to three attempts per page.
- **Prompt:** the same for all 8B runs, in Spanish, describing the volunteers' conventions
  (next section).

## The volunteers' conventions

Before choosing a prompt we counted what the volunteers actually wrote. Their conventions were
not the ones in the 27B's prompt:

| | Volunteers | 27B prompt |
|---|---|---|
| unmarked box or option on a form | `[_]` (about 3,000 times) | option name only |
| marked box | `[x]` (about 300) | `x` after the option |
| empty line to fill in | `[___]` (lines of any length; we made them one marker) | label only |
| signatures, stamps, photographs | left out | `[firma]`, `[sello: ...]`, `[fotografía]` |
| illegible words | left out | `[ilegible]` |
| line breaks | lines often joined: 15 lines per page on average | kept: 32 lines per page |

So we scored two ways: the character error rate (CER) of the text as written, conventions
included, and the CER of the **words only**, with every marker removed and line breaks
ignored, which compares the 27B fairly.

## Results

| Model | CER, words only (mean / median) | pages with CER > 0.5 | 27B-style markers | volunteers' box markers kept | lines not in the reference |
|---|---|---|---|---|---|
| Qwen3.6-27B, untrained (current pipeline) | 0.142 / 0.093 | 7 | on 27% of pages | 0% | 7.6% |
| Qwen3-VL-8B, untrained | 0.271 / 0.101 | 15 | 1% | 49% | 11.8% |
| Qwen3-VL-8B, untrained, 2,048 px | 0.312 / 0.087 | 12 | 1% | 51% | 15.1% |
| Qwen3-VL-8B + 100 pages | 0.183 / 0.098 | 12 | 0% | 80% | 10.3% |
| Qwen3-VL-8B + 250 pages | 0.114 / 0.074 | 4 | 0% | 77% | 8.3% |
| **Qwen3-VL-8B + 472 pages** | **0.122 / 0.067** | **2** | 0.6% | **86%** | **7.4%** |
| Qwen3-VL-8B + 472 pages, 2,048 px | 0.112 / 0.069 | 4 | 0.6% | 86% | 7.6% |

165 test pages. Lower is better except for the box markers. "Box markers kept" is the share
of test pages with box markers in the reference (35) where the model's answer also has them.
"Lines not in the reference" are answer lines that do not appear, even approximately, anywhere
in the volunteers' text: a rough measure of invented text, such as form labels read from the
back of the sheet. On the 60 pages of the public cases the order is the same (27B 0.128 / 0.086;
472 pages at 2,048 px 0.108 / 0.061).

## What this shows

- **A few hundred corrected pages were enough to match the 27B.** From 250 pages on, the
  fine-tuned 8B made fewer errors on a typical page than the 27B (median 0.067–0.074 vs 0.093)
  and failed on fewer pages (2–4 vs 7). This is a model you can run on one GPU at a fraction of
  the cost per page.
- **Untrained, the 8B read a typical page about as well as the 27B, but failed more often.**
  Its median was close (0.101 vs 0.093); its mean was twice as high because 15 pages went
  badly wrong. Fine-tuning fixed the failures more than the typical page, as in
  [Dutch archives](dutch-archives.md).
- **Conventions came with training, not with the prompt.** The prompt described the box
  markers, and the untrained model used them on half the pages that needed them; after
  training, on 77–86%. The 27B, whose prompt asked for different markers, never used them,
  and put markers the volunteers do not use on a quarter of its pages. If your corrected
  transcriptions follow a convention, a model trained on them follows it; a prompt only
  partly does.
- **100 pages was not enough.** The 8B trained on 100 pages learned the markers but still
  failed on 12 pages.
- **Larger images did not help.** 2,048 px instead of 1,536 px changed the error rate within
  the noise, both untrained and trained, and took longer.
- **Fine-tuning did not add invented text.** The share of answer lines with no counterpart in
  the reference fell from 11.8% (untrained) to 7.4%, about the 27B's level.

## What went wrong first: invisible text in the training data

The first round of training used the volunteers' text as it was. The fine-tuned models then
ran to the 4,096-token limit on 13–21 of the 165 test pages, and those pages came back short
and mostly wrong. The answers did not look like loops: every line was different, and the text
was shorter than the reference.

The cause was in the training text. 261 volunteer transcriptions contained long runs of
spaces and non-breaking spaces (U+00A0), left from the layout of the web form they were typed
into. They are invisible when you read the text. The models learned to write them, and on some
pages started a run and never stopped. Because answers are stripped of trailing whitespace,
the run disappeared from the saved answer, and so did the evidence of a loop.

Two changes followed:

- **Clean the training text before training.** We now replace non-breaking spaces with
  ordinary spaces and collapse runs of blank lines. See
  [Check your training data](../data.md#check-your-training-data-optional).
- **`predict.py` now catches whitespace loops.** An answer that reaches the token limit but
  has fewer than one visible character for every two tokens is treated as a loop: it is
  retried with `retry_loops` and counted as a loop.

With the cleaned text, the token-limit failures disappeared (0–1 page per run).

## Reading the forms

Many GAM pages are printed forms: numbered questions with options to mark (*casado*,
*soltero*, *unido*) and lines to fill in. The project reads them with the 27B, up to four times
per question (from the transcription, from the image, and re-reads where those disagree), and
keeps an answer when the reads agree. Can an 8B learn to do this in one read?

- **Task:** a form page in, JSON out: for every printed question, its number, its text, the
  options that are marked, and what was written in the answer.
- **References:** the 27B pipeline's agreed answers. They are machine readings, not hand checks,
  so the scores below measure agreement with that pipeline.
- **Training:** pages whose answers all agree, from training folders: 3,089 pages with 8,093
  answers. **Test:** 300 form pages from held-out folders (13 from the public cases), scored on
  their 1,223 agreed answers. Same model and settings as above; all pages trained 2 epochs.

| Model | questions found | marked options exactly right | marked options F1 | written answer exactly right |
|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 99% | 31% | 0.45 | 31% |
| + 250 pages | 77% | 49% | 0.63 | 23% |
| + 1,000 pages | 91% | 69% | 0.79 | 34% |
| + all 3,089 pages | 94% | **73%** | **0.82** | 36% |

- **The format was never the problem.** Untrained, the model returned valid JSON on 299 of 300
  pages and found almost every question. It read the marks wrong: one question in three
  exactly right.
- **Training taught it to read the marks, and kept improving with more pages.** From 31% to
  73% of questions exactly right; the 13 public-case pages followed the same trend (F1 0.63
  → 0.84).
- **250 pages was a bad middle.** The model learned the marks but skipped a quarter of the
  questions.
- **Written answers hardly changed** (31% → 36% exactly right). Those references come from a
  single read rather than agreement, so they are noisier; this result says little either way.

Training took 19 minutes (250 pages), 74 (1,000) and 2.5 hours (3,089); reading the 300 test
pages took 22–29 minutes.

## Checking transcriptions automatically

Can a small checking model find the bad transcriptions without a reference? We ran
[ocr-decision-0.8b](https://huggingface.co/davanstrien/ocr-decision-0.8b) (`verify.py`) on
every 8B transcription above, and the project had already run it on 818 pages of the 27B's.

- **As a general quality check it was weak on these pages.** Asked whether a transcription
  adds text, misses text or loops, its answers separated the bad pages (CER above 0.2) from the
  rest only a little better than chance: AUROC 0.58–0.62 for the 8B runs, 0.64–0.67 for the
  27B's. On printed books the same checks reach 0.9 and more. GAM pages are mostly handwritten
  or typed, often on forms, which the model has seen little of.
- **It caught the gross failures.** Of the 49 first-round pages that ran into the invisible
  whitespace, it flagged 48 (as missing text), and 47 of the other 389.
- **It sorted pages well.** Its answer to "Is this page a printed form?" separated the pages
  where the pipeline found form questions from the rest with an AUROC of 0.93, enough to send
  forms to the form prompt and the rest to transcription.

## Costs

On one 80 GB A100: training took 9 minutes (100 pages), 21 (250), 39 (472) and 67 (472 at
2,048 px). Transcribing the 165 test pages took 33–55 minutes per model at batch size 4.
Building the training set from the project's image files took 10 minutes on a CPU node.

## Limits

- **The references are volunteer transcriptions.** Many were corrected from earlier machine
  output, and we did not check them. A model that writes what the volunteers wrote is
  following their choices, including their omissions.
- **Line breaks were not scored.** The volunteers often joined lines, so we compared text with
  line breaks ignored. If you need the page's lines, this test does not tell you whether you
  get them.
- **One run per setting.** Differences of a few hundredths between the fine-tuned runs are
  within what repeated runs vary by in our other case studies.

The scripts are in
[`experiments/gam_transcription.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/gam_transcription.py);
the totals in `experiments/gam_transcription.csv`.
