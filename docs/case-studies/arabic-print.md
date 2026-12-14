---
use_cases: [M6]
---

# Printed Arabic books

Scanned Arabic books are print, not handwriting, but Arabic print is harder to read than
Latin print. The letters join, change shape with their position in the word, and may
carry vowel marks. How do general, specialist and frontier models read printed Arabic
book pages, and how much do a hundred corrected pages help?

**In short:** the frontier models were far ahead: Claude and GPT got about 7 characters
in 100 wrong, and on a typical page fewer than 3 in 100. Untrained, Qwen3-VL-8B got more
than 4 in 10 wrong, and CHURRO-3B, which was trained on no Arabic print, did little
better. The best model on Della was PaddleOCR-VL-1.8, a 0.9B OCR model, at 0.18.
Fine-tuning Qwen3-VL-8B on 127 pages took 9 minutes and brought it to 0.25: the same
as PaddleOCR on a typical page, but still well behind the frontier models.

- **Data:** [Misraj-DocOCR](https://huggingface.co/datasets/Misraj/Misraj-DocOCR)
  (Apache-2.0), a benchmark of 400 checked Arabic document pages, scanned and digital.
  We kept the 227 pages of running text: no tables, pictures or watermarks, and at
  least 500 characters each. We stripped the Markdown from the transcriptions, leaving
  plain text. Most of these are book pages; a few are reports, articles or product
  pages.
- **Testing:** 100 of the pages, chosen at random.
- **Training:** the other 127 pages (or 50 of them). They come from other books in the
  same benchmark, so they resemble the test pages more than a public dataset would
  resemble your scans.

CER is the character error rate: 0.05 means one character in 20 is wrong, and lower is
better.

## Results

All 100 test pages. A *runaway* is an answer more than twice as long as its page: the
model repeated itself, or, in Gemini's case, wrote a dotted line 64,000 characters long.
One runaway can outweigh a hundred good pages in the CER, so the last column leaves them
out.

| Model | CER | median page | pages > 0.5 wrong | runaways | CER without runaways |
|---|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.430 | 0.234 | 32 | 4 | 0.343 |
| CHURRO-3B | 0.407 | 0.149 | 18 | 4 | 0.259 |
| PaddleOCR-VL-1.8 (0.9B) | 0.184 | 0.066 | 9 | 1 | 0.167 |
| Qwen3-VL-8B + 50 pages | 0.314 | 0.077 | 15 | 2 | 0.197 |
| Qwen3-VL-8B + 127 pages | 0.253 | 0.061 | 10 | 2 | 0.147 |
| Gemini 3.1 Pro | 0.510 | 0.030 | 7 | 1 | 0.106 |
| GPT-6.2 | 0.067 | 0.032 | 2 | 0 | 0.067 |
| **Claude Opus 5.5** | **0.065** | **0.027** | **1** | **0** | **0.065** |

Training took 4 minutes for 50 pages and 9 minutes for 127, on one A100. Transcribing
took 17–64 seconds a page with the models on Della.

(Frontier models through the Princeton AI Sandbox, December 2026, without examples in
the prompt.) Gemini declined 3 pages as possibly copyrighted text; they count as wrong.

## What this shows

- **For printed Arabic, use a frontier model if your material may go to an API.** On a
  typical page Claude and GPT got 3 characters in 100 wrong. No model on Della came
  close.
- **If it can't leave the cluster, try PaddleOCR-VL-1.8 first.** It is small, needs no
  training, and had the fewest bad pages of the models on Della.
- **Fine-tuning helps, but a hundred pages are not enough to catch up.** 127 pages cut
  Qwen3-VL-8B's error rate from 0.34 to 0.15 (runaways set aside). The fine-tuned model
  still swaps names for similar-looking ones: the poet *al-Jawāhirī* (الجواهري) became
  المجاهري, and *al-Bayātī* (البياتي) became البكائي.
- **Check for runaways.** Every model on Della, and Gemini once, produced at least one
  answer many times longer than the page, repeating a word, a list entry or a string of
  digits until the output limit. `predict.py` marks answers that hit the output
  limit; look at those before you trust a batch.

**Not yet tested:** older or damaged prints and lithographs; Persian, Ottoman Turkish
and Urdu print; training on synthetic pages; training on a few hundred pages of the
same book you want to transcribe, which is the usual case and probably helps more than
pages from other books.

## Reproduce it

The runner is
[`experiments/pilots.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/pilots.py)
(pilot `ar_print`). Download the benchmark on the login node with
`python fetch.py dataset Misraj/Misraj-DocOCR`. Then write `data/misraj_books/` as a
folder dataset: each kept page's image under `images/`, and a `metadata.jsonl` with
`file_name`, the plain text as `response`, and `split` (`test` for 100 random pages,
seed 1, `train` for the rest). `data/misraj_books/SOURCE.txt` records the rule.

```bash
python experiments/pilots.py configs ar_print
python experiments/pilots.py submit ar_print
python experiments/pilots.py collect
```

The frontier models were scored with
`python api_predict.py run experiments/configs/api_pilots/ar_print/test.yaml`
and one `--model` per model.
