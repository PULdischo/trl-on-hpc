---
use_cases: [M1, M2, M3, M4, M5, M6, M7, M8, M9, N4, N6]
---

# Fine-tune, use a specialist, or call an API?

Before you transcribe hundreds of pages to train a model, find out whether you need to.
This page sums up what our experiments found. The numbers behind each step are in
[How much data and time](how-much-data.md), [Which model?](choosing-a-model.md) and the
[case studies](../case-studies/index.md).

## In short

| Your material | Start with | Fine-tune when |
|---|---|---|
| **Unusual transcription conventions**: diplomatic transcription, special letters (MUFI), abbreviation marks you want kept | fine-tuning on your own lines | from the start: 8 transcribed pages beat every frontier model on Old Norse |
| **Ordinary but difficult handwriting** in a language the big models know (17th-century Dutch, early-modern Spanish, [19th-century English letters](../case-studies/english-cursive.md)) | a frontier model, if you may send the material to an API | the material can't leave the cluster, there is too much to pay for per page, or you need a model that won't change; then fine-tune **CHURRO-3B** on about 500 pages |
| **Print** | CHURRO-3B or a frontier model with 3 examples | you want the spelling as printed: untrained models modernize it. 179 pages of 1834 Icelandic Fraktur cut errors 13-fold, to under 1% |
| **Lines** already segmented in eScriptorium or Transkribus | fine-tuning on lines | 1,000 lines (about 35 pages) gets a model level with the best frontier model on medieval French |
| **A script the big models barely read** (Syriac in our tests) | fine-tuning, on lines or columns | from the start: 400 Syriac columns gave CER 0.11, five times better than the best frontier model ([case study](../case-studies/non-latin-scripts.md)) |
| **A language in another language's script** (Aljamiado: Spanish in Arabic script) | fine-tuning on your own lines | from the start: the frontier models read it as Arabic (CER 0.39); 1,000 lines gave 0.10 ([case study](../case-studies/aljamiado.md)) |
| **Arabic or Chinese manuscripts** | a frontier model, or CHURRO-3B if the material can't leave the cluster | the material can't leave the cluster and CHURRO-3B reads it poorly; 500 pages were not enough to catch up with the frontier models |
| **Printed books in Arabic script** | a frontier model; PaddleOCR-VL-1.8 if the material can't leave the cluster | you have a few hundred corrected pages of the same books: 127 pages from other books halved the error but stayed well behind the frontier models ([case study](../case-studies/arabic-print.md)) |
| **Newspapers** and other dense multi-column pages | segmenting the page into regions, then any model | you want the last few percent: 500 regions beat every frontier model ([case study](../case-studies/newspapers.md)) |

## Step by step

1. **Pick 20–50 pages and transcribe them carefully.** You need them whatever you do:
   they are your test set. Split by document or volume, not by page, so the test
   resembles material the model has not seen.
2. **Score the candidates on those pages, without training.**
   - A frontier model, with no examples and with 3 example pages in the prompt
     (`api_predict.py`; only for material you may share with the provider).
   - CHURRO-3B, if [CHURRO-DS covers your language and period](languages.md).
   - Qwen3-VL-8B, as the baseline for fine-tuning.
3. **Look at the median *and* at the failed pages.** A model that reads a typical page
   well can still loop or stop on 1 page in 5; the overall CER shows this, the median
   does not.
4. **If a model is already good enough and you may use it, stop there.** On Dutch archival
   handwriting, GPT-6.2 with no examples (median CER 0.08) beat everything we trained
   (0.12, CHURRO-3B after all 844 pages).
5. **Otherwise, fine-tune, and plan for enough data.**
   - Conventions are learned fast: 423 lines (8 pages) were enough on Old Norse.
     Train 6–10 epochs on fewer than ~500 lines.
   - Whole handwritten pages need more: below about 200 lines or 100 pages, training
     made both models *worse*: more pages looped or failed. Plan for 500 pages, or
     use lines.
   - With 100 pages or fewer, add related public data (CHURRO-DS, HTR-United). In our
     Dutch runs, 1,000 CHURRO-DS pages cut the failed pages from 21 to 8.
   - Fine-tuning CHURRO-3B on few pages, a higher learning rate (`5e-4`) helped
     transcription, but it erased the model's other abilities (JSON, tables, questions about
     documents). Keep `1e-4` if you will use the model for anything else; see
     [Beyond plain text](beyond-plain-text.md).
   - Clean the transcriptions first: invisible characters such as runs of non-breaking
     spaces get learned too, and can make the model run to the token limit
     ([GAM case study](../case-studies/gam.md#what-went-wrong-first-invisible-text-in-the-training-data)).
6. **Score the fine-tuned model on the same test pages** and compare.
7. **Before using it on other material, test it there too.** A model fine-tuned on one
   Dutch archive did *worse* than the untrained one on another; frontier models carried
   over. See [Dutch archives](../case-studies/dutch-archives.md#does-a-model-trained-on-one-archive-read-another).
8. **Keep the whole vision tower in the LoRA targets** (`preset:language+vision`, as the
   example configs do). For new letter shapes, ligatures and abbreviation marks it matters
   more than the language model, and training all of it rather than only its MLP layers
   gave 3–8% lower error rates on lines at almost no extra cost; see
   [Vision or language?](../case-studies/vision-or-language.md#should-the-default-train-the-whole-vision-tower).

## Things that cost us time

- **Loops.** Local models on whole pages sometimes repeat a phrase or a row of dashes
  until the token limit. Use `predict: {retry_loops: {no_repeat_ngram_size: 12}}`, and
  give prediction jobs time: a lightly trained 8B took 80 minutes for 56 pages.
- **Large scans.** Set `max_image_size` (1536 works) at the top of `data:`. Unresized
  8,000-px scans made training 8× slower.
- **Abbreviation marks.** No model, frontier or fine-tuned on 500 pages, got more than
  about a third of the Dutch abbreviation marks right. If they matter to you, transcribe
  them consistently and expect to need more data, or work on lines.
- **API refusals and changes.** Gemini refused 12 of 60 public-domain printed pages as
  copyrighted. "Preview" models disappear. A fine-tuned model stays the same.

## How this compares with published work

Most of these findings agree with other studies of text recognition; a few qualify them,
and some have not been tested elsewhere. A small conventional recognizer such as kraken can
match a fine-tuned VLM when your pages are already segmented into lines. See
[What the field has found](related-work.md).
