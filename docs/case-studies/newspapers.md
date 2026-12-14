---
use_cases: [M7]
---

# Historical newspapers: whole pages or regions?

A newspaper page holds far more text than a letter or a book page: several columns,
headlines, small print, tables and advertisements. Can a vision-language model read a
whole page at once, or does it need the page cut into pieces first? And once it is cut
up, how do a small OCR model, a fine-tuned model and the frontier models compare?

**In short:** read whole, the pages failed (CER 0.60): many were too long for the
model's output, and the columns came out in a different order from the transcription.
Read region by region, every model did well, even untrained (0.08). Fine-tuning
Qwen3-VL-8B on 500 regions, which took 15 minutes, brought the error rate to 0.05, below
all three frontier models. 3,000 regions did not improve on 500.

- **Data:** the [NewsEye / READ OCR training set](https://zenodo.org/records/4293602)
  of French newspapers from the 18th to the early 20th century, from the Bibliothèque
  nationale de France (CC BY 4.0). 135 pages in PAGE XML with corrected text, split
  into text regions: mostly paragraphs and headings, a median of 96 characters each.
- **Testing:** 21 pages (2,564 regions): the 8 pages of the official validation set and
  every 10th page of the training set.
- **Training:** regions from the other 114 pages.

CER is the character error rate: 0.05 means one character in 20 is wrong, and lower is
better.

## Whole pages fail

The test pages hold a median of 21,500 characters, roughly 5,000 tokens of output; the
longest need more than 8,192.
Untrained Qwen3-VL-8B, given each whole page at 2,560 pixels and up to 8,192 tokens:

| | Result |
|---|---|
| CER | 0.60 |
| Pages more than half wrong | 15 of 21 |
| Pages cut off at 8,192 tokens | 9 |
| Pages that ended in a repetition loop | 3 |
| Errors ignoring the order of characters | 0.24 |
| Time per page | 132 s |

Ignoring order, the error falls from 0.60 to 0.24: much of the text was read, but in a
different order from the transcription, or not reached before the output limit.

## Regions work

The same 21 pages, read one region at a time. *Joined pages* puts each page's regions back
together in order and scores the whole page, for comparison with the table above.

| Model | CER | median region | regions > 0.5 wrong | joined pages | time per region |
|---|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.084 | 0.028 | 211 | 0.083 | 1.1 s |
| PaddleOCR-VL-1.8 (0.9B), untrained | 0.086 | 0.045 | 136 | 0.085 | 0.9 s |
| **Qwen3-VL-8B + 500 regions** | **0.050** | **0.015** | **61** | **0.049** | 1.9 s |
| Qwen3-VL-8B + 3,000 regions | 0.049 | 0.013 | 59 | 0.049 | 2.0 s |

Training took 15 minutes for 500 regions and 90 minutes for 3,000, on one A100.
PaddleOCR-VL-1.8 is an OCR model for single page elements; we gave it its own prompt,
`OCR:`.

The frontier models read a random 300 of the test regions. On those same 300:

| Model | CER | regions > 0.5 wrong |
|---|---|---|
| Qwen3-VL-8B, untrained | 0.098 | 34 |
| PaddleOCR-VL-1.8, untrained | 0.094 | 21 |
| Claude Opus 5.5 | 0.091 | 33 |
| GPT-6.2 | 0.078 | 23 |
| Gemini 3.1 Pro | 0.073 | 21 |
| **Qwen3-VL-8B + 500 regions** | **0.054** | **10** |
| Qwen3-VL-8B + 3,000 regions | 0.060 | 10 |

(Frontier models through the Princeton AI Sandbox, December 2026, without examples in
the prompt.)

## Errors in the reference

We also counted plausible-word substitutions with
[misnomer](https://github.com/apjanco/misnomer). It aligns each answer with the
transcription word by word and marks substitutions where the wrong word is close to the
right one. On these regions it showed that many of the "errors" are in the transcription,
not in the answers.

In the 300 regions all seven models read, misnomer flagged 268 words where all seven
gave the same reading and the transcription has something else. That is 2.8% of the
words, in 92 of the 300 regions, and a lower bound: it counts only the substitutions
misnomer marked as close in meaning. Nearly all are OCR errors left in the transcription:

| Transcription | All seven models |
|---|---|
| *compAtraisoiis* | *comparaisons* |
| *oomipensés* | *compensés* |
| *tragioues* | *tragiques* |
| *Sponts* | *Sports* |
| *dos*, *do* | *des*, *de* |

So part of the remaining error rate of about 5% is the transcription's, and the true
differences between the models are smaller than the CER suggests. Leaving those shared
words out, the frontier models made almost no plausible-word substitutions of their own:
at most 2 in 9,400 words. The models on Della made 1 to 3 per 1,000 words, and the
500-region model made the fewest of them, 1.2 per 1,000.

## What this shows

- **Cut newspaper pages into regions before transcribing.** A whole page is too long and
  too complex to read in one answer. If your pages are not segmented, segment them first,
  for example in eScriptorium, then transcribe the regions or lines with `--xml` (see
  [Correct in eScriptorium](../escriptorium.md)).
- **Once the page is segmented, most models read print well.** Untrained models, including
  a 0.9B OCR model, were within 0.03 of the frontier models.
- **A few hundred corrected regions give the best results.** 500 regions cut the error
  by 40% and beat every frontier model. 3,000 did not help further. Two things limit
  the score from here: regions whose box also takes in part of a neighboring region, so
  the model reads text the transcription leaves out, and OCR errors left in the
  transcription itself (see above).
- **Check that your ground truth is corrected text.** Even the corrected set has OCR
  errors in at least 3 words in 100. Words that every model reads the same way, against
  the transcription, are a quick way to find them. We first used NewsEye's
  [layout dataset](https://zenodo.org/records/4600636), made for finding article
  boundaries. Its text had not been corrected: models were marked wrong where they read
  the page better than the reference (*125 Centimes le BILLET* for a reference
  *(5 Crimer le BILI*). Training on such text teaches a model OCR errors. Read a few
  pages of any dataset before you train on it.
- **Look for encoding damage.** 12 of the 135 files in the corrected set contain
  characters encoded twice (*â€”* for *—*). We repaired them with `char_map`; see
  [Choose your transcription conventions](../guidance/conventions.md).

**Not yet tested:** reading by line instead of by region; PaddleOCR's own page pipeline,
which finds the layout itself; tables and advertisements, which this dataset barely
transcribes; non-French newspapers.

## Reproduce it

The runner is
[`experiments/pilots.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/pilots.py)
(pilots `news_pages` and `news_regions`). Download the data on the login node, then
build the split: the files of `ATR_ValidationSet_BnF_Newseye_M2+` and every 10th file of
`ATR_TrainingSet_BnF_Newseye_M2+` in `data/newseye_fr_ocr/split/test/`, the rest in
`split/train/`.

```bash
python fetch.py zenodo 4293602 data/newseye_fr_ocr
python experiments/pilots.py configs news_pages news_regions
python experiments/pilots.py submit news_pages news_regions
python experiments/pilots.py collect
```

The frontier models were scored with
`python api_predict.py run experiments/configs/api_pilots/news_regions/test.yaml --limit news_regions=300`
and one `--model` per model.
