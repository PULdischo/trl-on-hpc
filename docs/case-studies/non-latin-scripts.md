---
use_cases: [M4, M8]
---

# Arabic, Syriac and Chinese handwriting

General vision-language models are trained mostly on modern print in a few scripts. How
far can you get with historical handwriting in a script they read poorly or not at all,
and how much transcribed material does it take? We tested three scripts: Arabic and
Chinese manuscripts from [CHURRO-DS](https://huggingface.co/datasets/stanford-oval/churro-dataset),
and a Syriac manuscript.

**In short:** untrained, Qwen3-VL-8B could not read any of the three. On Syriac,
fine-tuning on 400 columns (17 minutes of training) brought the error rate to 0.11, five
times better than the best frontier model; Claude refused a fifth of the columns. On
Arabic and Chinese pages the frontier models were best (0.21–0.24 and 0.35–0.38). There,
500 training pages helped Qwen3-VL-8B a lot but not enough to catch up, and the
specialist CHURRO-3B came close on Arabic.

CER is the character error rate: 0.10 means one character in ten is wrong, and lower is
better. It can exceed 1 when a model writes much more than the page holds, for example in
a repetition loop.

## Syriac: one manuscript, by column

- **Data:** MS Jerusalem, Saint Mark's Monastery 36, a manuscript in Estrangelo script;
  ground truth from the Vienna 2025 HTR Winter School
  ([Zenodo](https://zenodo.org/records/18157525), CC BY 4.0). Each photo
  shows two pages with two columns each.
- **Unit:** one column (33 lines, about 500 characters), cropped from the
  `MainZone` regions of the PAGE XML. A whole photo would need about 4,000 tokens of
  output; a column is closer to a page of a book.
- **Split:** the last 30 photos (120 columns), contiguous, for testing; columns from the
  other 103 photos for training.

| Model | CER | median CER | columns with CER > 0.5 | training time |
|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 2.21 | 1.99 | 120 of 120 | – |
| Qwen3-VL-8B + 100 columns (3,300 lines) | 0.52 | 0.48 | 39 | 4 min |
| **Qwen3-VL-8B + 400 columns (13,200 lines)** | **0.11** | **0.09** | **0** | 17 min |

Untrained, the model did not produce Syriac at all: 84 of the 120 answers ended in a
repetition loop. 100 columns taught it the script but not well enough; 400 columns made
it usable, with no column more than half wrong.

The frontier models read a random 60 of the test columns. On those same 60:

| Model | CER | columns > 0.5 wrong |
|---|---|---|
| Claude Opus 5.5 | 0.75 | 60 (13 refused, 13 cut off) |
| GPT-6.2 | 0.58 | 57 |
| Gemini 3.1 Pro | 0.56 | 14 |
| Qwen3-VL-8B + 100 columns | 0.51 | 20 |
| **Qwen3-VL-8B + 400 columns** | **0.11** | **0** |

Claude returned a refusal, with no text, for 13 columns, and on 13 more it reached the
4,096-token output limit after 3,000–4,000 tokens of reasoning, leaving little or no
transcription. We scored what it returned. The frontier models recognize
Syriac and get some of it right, but none was usable on this manuscript.

## Arabic and Chinese: many collections, by page

- **Data:** CHURRO-DS handwriting (for research use). Arabic: seven collections, from
  medieval grammatical treatises to 20th-century documents (2,307 training pages).
  Chinese: five collections, including classical texts, Buddhist sutras, family records
  and Vietnamese Nôm chronicles (5,053 training pages).
- **Testing:** CHURRO-DS's own dev and test pages for these collections, 60 pages per
  script. They are never trained on.
- **Training:** a random 100 or 500 of the training pages, 3 epochs.

| Model | Arabic CER | Arabic median | Chinese CER | Chinese median |
|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.97 | 0.80 | 0.85 | 0.31 |
| CHURRO-3B, untrained | **0.28** | **0.21** | 0.45 | **0.20** |
| Qwen3-VL-8B + 100 pages | 0.51 | 0.39 | 0.88 | 0.30 |
| Qwen3-VL-8B + 500 pages | 0.44 | 0.30 | 0.41 | 0.24 |
| Claude Opus 5.5 | 0.23 | 0.18 | 0.38 | 0.21 |
| GPT-6.2 | 0.24 | 0.21 | **0.35** | 0.24 |
| Gemini 3.1 Pro | **0.21** | **0.15** | 0.37 | **0.17** |

(Frontier models through the Princeton AI Sandbox, December 2026, without examples in
the prompt. Gemini stopped one Arabic page after a fifth of its text, flagging it as recitation of a
known text.)

Training took 7 minutes for 100 pages and 35 minutes for 500 on one A100. Reading took
10–46 seconds per page.

/// note | CHURRO-3B has seen these collections
CHURRO-3B was trained on the CHURRO-DS training split, which includes thousands of other
pages from these same collections. Our test pages are not among them, but its handwriting
and conventions are familiar to the model. On your own collection it may do less well;
score it on your own pages first, as in
[Route C of the walkthrough](../walkthrough.md#route-c-both-measured-on-your-own-pages).
///

The averages hide large differences between collections. CER by Chinese collection:

| Collection | untrained | CHURRO-3B | + 500 pages | best frontier model |
|---|---|---|---|---|
| Family record books (hdrc) | 1.08 | 0.58 | 0.28 | **0.27** (Gemini) |
| Buddhist sutras (tkh) | 0.92 | **0.11** | 0.14 | 0.13 (Gemini) |
| Classical texts (mth2) | 0.60 | 0.45 | **0.44** | 0.46 (Claude) |
| Excerpts from classical texts (m5hisdoc) | 1.09 | 0.70 | 0.57 | **0.41** (GPT) |
| Vietnamese Nôm chronicles (nomnaocr) | 0.33 | 0.17 | 0.47 | **0.16** (Gemini) |

The Nôm chronicles have only 77 training pages, so few of them were in the random 500,
and the fine-tuned model got worse on them. A model learns the collections it trains on.

Chinese texts can write the same character in more than one form: the frontier models
often wrote traditional forms (隨, 卽) where the transcriptions have other variants (随,
即). Converting both to simplified characters before scoring lowered their CER by only
0.01–0.02, so variant forms explain little of the error.

## What this shows

- **For a script the frontier models barely know, fine-tune.** Syriac went from no
  output at all to 0.11 with 400 columns, five times better than the best frontier model.
  The amount of text matters more than the number of images: 100 columns, already 3,300
  lines, were not enough.
- **For Arabic and Chinese manuscripts, try the frontier models and CHURRO-3B first.**
  If you may send your images to an API, the frontier models were the most accurate
  without any training. If not, untrained CHURRO-3B did as well as or better than a
  general model trained on 500 pages, on collections like CHURRO-DS's. See
  [Which model?](../guidance/choosing-a-model.md).
- **Train on the collections you will transcribe.** Gains came where the training pages
  came from, and the collection with fewest training pages got worse. If your material
  is one collection, train on pages of that collection.
- **Expect wide variation within a script.** Per-collection error rates ranged from 0.11
  to 0.70 for the same model. Score on test pages from each kind of document you have.

**Not yet tested:** frontier models with example pages in the prompt; Arabic print and
Garshuni, for which we found no openly licensed training data; more than 500 pages of
Arabic or Chinese; fine-tuning CHURRO-3B on these scripts.

## Reproduce it

The runner is
[`experiments/pilots.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/pilots.py)
(pilots `syr_columns`, `ar_handwriting` and `zh_handwriting`):

```bash
python experiments/pilots.py configs syr_columns ar_handwriting zh_handwriting
python experiments/pilots.py submit syr_columns ar_handwriting zh_handwriting
python experiments/pilots.py collect
```

The frontier models were scored with `api_predict.py` on the configs in
`experiments/configs/api_pilots/` (`--limit syr_columns=60` for Syriac).

The Syriac split is built from the Zenodo record by putting the last 30 photos in
`data/syriac_smm36/pages_split/test/` and the rest in `train/`.
