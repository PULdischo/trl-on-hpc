---
use_cases: [M2, N6]
---

# Dutch archives: whole pages from the States General

Most archive projects have a few hundred transcribed pages and a collection of thousands
more. Is it better to fine-tune a general model on those pages, to start from a specialist
model, or to add related pages from a public dataset? We tested this on 17th–18th-century
Dutch archival handwriting from the Nationaal Archief.

**In short:** with no training at all, a frontier model (GPT-6.2) read these pages best.
Among models you can run yourself, the specialist CHURRO-3B fine-tuned on this archive did
best, with a median error of about one character in eight. But a model fine-tuned on one
archive read another archive *worse* than before, so test again before reusing it.

- **Data:** [Staten-Generaal ground truth](https://zenodo.org/records/19551834)
  (Nationaal Archief, archive 1.01.02, CC BY 4.0): 904 PAGE XML pages
  from 814 inventory numbers. Resolutions, registers, letters, accounts.
- **Testing:** 60 pages (56 with text) from 55 inventory numbers, none of which has any
  page in training. This is closer to "new documents from the same archive" than a
  random page split would be.
- **Training:** random subsets of the other 844 pages, whole pages, 3 epochs, LoRA r=16.
- **Related data:** CHURRO-DS has 3,202 pages of Dutch handwriting, none from this
  archive. Its Nationaal Archief pages are all from the VOC archive (1.04.02).

| Model | CER | median CER | pages with CER > 0.5 | pages that hit the token limit |
|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.67 | 0.30 | 18 | 10 |
| Qwen3-VL-8B + 50 pages | 1.03 | 0.36 | 22 | 15 |
| Qwen3-VL-8B + 100 pages | 1.00 | 0.29 | 21 | 13 |
| Qwen3-VL-8B + 500 pages | 0.50 | 0.18 | 11 | 5 |
| Qwen3-VL-8B + 500 pages, whole vision tower trained (the new default) | 0.25 | 0.18 | 8 | 1 |
| Qwen3-VL-8B + 100 pages + 1,000 CHURRO Dutch pages | 0.34 | 0.20 | 8 | 2 |
| CHURRO-3B, untrained | 0.24 | 0.21 | 4 | 2 |
| CHURRO-3B + 100 pages | 0.34 | 0.18 | 9 | 1 |
| CHURRO-3B + 100 pages, learning rate 5e-4 | 0.24 | 0.18 | 5 | 0 |
| CHURRO-3B + 500 pages | 0.17 | 0.13 | 3 | 0 |
| CHURRO-3B + 500 pages, learning rate 5e-4 | 0.22 | 0.12 | 4 | 1 |
| **CHURRO-3B + all 844 pages, learning rate 5e-4** | **0.17** | **0.12** | **3** | **0** |
| Qwen3-VL-8B + 500 pages + 1,000 CHURRO Dutch pages | 0.35 | 0.15 | 7 | 4 |
| Claude Opus 5.5, no examples / 3 example pages | 0.16 / 0.15 | 0.10 / 0.10 | 5 / 3 | 2 / 2 |
| Gemini 3.1 Pro (preview), no examples / 3 example pages | 0.34 / 0.34 | 0.12 / 0.09 | 7 / 6 | 4 / 4 |
| **GPT-6.2, no examples / 3 example pages** | **0.13 / 0.12** | **0.08 / 0.08** | **4 / 3** | **0 / 0** |

Lower is better in every column. CER (character error rate) is the share of characters
the model got wrong: 0.12 means about one in eight. It is over all characters of all test pages, so a page that loops (repeats until the token
limit) can count several times over: a CER above 1 means more wrong characters than the
reference has. The median shows a typical page. All local runs used `retry_loops`. The
frontier models were run with [`api_predict.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/api_predict.py)
through the Princeton AI Sandbox, with the same prompt, image size and 4,096-token limit;
the example pages came from the training split.

## What this shows

- **Frontier models read these pages best, with no training.** GPT-6.2 made about a
  quarter fewer errors on a typical page than the best model we trained (median 0.08 vs
  0.12, CHURRO-3B on all 844 training pages), and Claude was also ahead. Unlike the [Old Norse case](old-norse.md), there are
  no unusual conventions here for fine-tuning to teach: it is ordinary, if difficult,
  17th-century Dutch. Three example pages in the prompt helped only a little.
- **Among models you can run yourself, start from the specialist.** Untrained, CHURRO-3B
  already made fewer errors than the general 8B model did after 500 pages. Fine-tuned on
  500 pages from this archive, its median error fell from 0.21 to 0.13, and no page
  failed; all 844 pages at a higher learning rate brought it to 0.12. That is the choice when the material cannot be sent to an API, or there is too
  much of it to pay for per page. The higher learning rate has a cost, though: at 5e-4 the
  model lost its ability to return JSON or tables, which it kept at 1e-4
  ([Beyond plain text](../guidance/beyond-plain-text.md)).
- **On whole archival pages, the general model's problem is failing, not reading.**
  Qwen3-VL-8B's median page is not far behind (0.18 after 500 pages), but 1 in 5 pages
  came out wrong, mostly by repeating a phrase or a row of dashes until the token
  limit, on ordinary resolutions and letters as well as on accounts. Training the whole
  vision tower, the repo's default since our [vision-tower tests](vision-or-language.md#should-the-default-train-the-whole-vision-tower),
  halved the overall CER (0.50 to 0.25) with the median unchanged, because fewer pages
  failed. That is one run; on Spanish pages the number of failed pages varied as much
  between repeated runs.
- **Frontier models loop too.** Gemini repeated rows of dashes or dots until the token
  limit on 4 pages, which is why its overall CER (0.34) is far above its median.
  Claude's 2 capped pages were not loops but pages of more than 10,000 characters.
- **A little training can make things worse.** With 50 or 100 pages, the 8B looped
  *more* than without training, and CHURRO-3B at the default learning rate failed on
  more pages. A higher learning rate (5e-4) helped CHURRO-3B at 100 pages.
- **Related public data mostly fixes the failures.** Adding 1,000 CHURRO-DS Dutch pages
  to 100 archive pages cut the 8B's failed pages from 21 to 8 and its CER from 1.00 to
  0.34, without much change to the median page. It did not catch up with CHURRO-3B,
  which was trained on far more such pages.
- **Special characters stay hard.** The transcriptions mark abbreviations with
  combining macrons and overlines, and use ¦, æ and ƒ: about 100 such characters in the
  test set. Every model, local or frontier, got at least 60% of them wrong. 844
  pages was not enough to learn them, unlike the
  diplomatic conventions in the [Old Norse case study](old-norse.md), where they were
  most of what training taught.

**Costs.** Training took 6–43 minutes for the 8B (50–500 pages) and 12–93 minutes for
CHURRO-3B (100–844 pages) on one A100; the 8B with 1,100 and 1,500 pages took 84 and
118 minutes. Scoring 60 pages took
18–80 minutes, longest for models that loop. Set `max_image_size` (here 1536) at the top
of `data:`, not inside a source: in one of our runs it was ignored there, and training ran
8× slower on 8,800-px CHURRO scans. `data.py` now warns about this. The frontier run
(336 requests, 2.2M input and 0.3M output tokens) took under half an hour from a vis node.

## Does a model trained on one archive read another?

We tested the same models, without further training, on two other sets of Dutch handwriting:

- **Koloniën:** 55 pages from the Ministry of Colonies (Nationaal Archief 2.10.01/02,
  [CC BY 4.0](https://zenodo.org/records/19549948)), 19th century: letters, but also
  invoices, forms and registers with stamps and marginal numbers.
- **CHURRO-DS Dutch handwriting:** CHURRO's own 60 Dutch test pages (not scored with the
  frontier models).

Page CER depends on the order in which a model reads the regions of a page: on a form,
reading the stamp before the heading costs as much as misreading both. So we also report
a **word error that ignores order and line breaks** (missing plus extra words, divided by the
words on the page; it counts a misread word twice).

| Model | States General: CER / word error | Koloniën: CER / word error | CHURRO Dutch: CER |
|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.67 / 1.54 | 1.62 / 2.50 | 0.66 |
| Qwen3-VL-8B + 500 pages + 1,000 CHURRO pages | 0.35 / 0.85 | 0.59 / 0.96 | 0.23 |
| CHURRO-3B, untrained | 0.24 / 0.68 | 0.42 / 0.67 | **0.18** |
| CHURRO-3B + 500 pages | 0.17 / 0.49 | 0.57 / 0.92 | 0.19 |
| CHURRO-3B + all 844 pages, learning rate 5e-4 | 0.17 / 0.40 | 0.49 / 0.80 | 0.25 |
| Claude Opus 5.5, no examples | 0.16 / 0.42 | 0.34 / 0.33 | – |
| Gemini 3.1 Pro, no examples | 0.34 / 0.47 | **0.31 / 0.30** | – |
| GPT-6.2, no examples | **0.13 / 0.35** | 0.37 / 0.33 | – |

### What this shows

- **Fine-tuning on one archive made CHURRO-3B worse on another.** On Koloniën, every
  fine-tuned version did worse than the untrained one (word error 0.80–0.92 against
  0.67), and the more it trained on the States General, the worse it did on CHURRO's own
  Dutch pages (CER 0.18 → 0.19 → 0.25). A fine-tuned model is a model *for that
  collection*: test it again before using it on other material.
- **Frontier models carried over.** Their word error on Koloniën (0.30–0.33) was no worse
  than on the States General. Their high page CER there comes from reading order on forms,
  not from misreading: GPT-6.2 read nearly every line of a typical invoice correctly but
  put the stamp and the marginal numbers in a different place.
- **For forms and registers, check reading order before judging a model.** If you need
  the text in a fixed order (for search, the order matters little; for an edition, it
  matters a lot), transcribe by region (`unit: region`) rather than by page.

## Reproduce it

**Not yet tested:** 50 pages with CHURRO data mixed in, and line-level training on these
archives. The runner is
[`experiments/dutch_archive.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/dutch_archive.py);
results are in
[`experiments/dutch_archive_results.csv`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/dutch_archive_results.csv).
