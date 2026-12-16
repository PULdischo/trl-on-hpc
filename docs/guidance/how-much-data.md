---
use_cases: [M1, M2, M7]
---

# How much data and time

How many transcribed pages does fine-tuning need, how long does it take, and how much
better does the model get? We measured it for three kinds of material.

**In short:** printed pages need little or no training (50–250 pages); handwriting keeps
improving with every page you add. If your transcriptions are already segmented into
lines, train on lines: 1,000 lines, about 35 pages, did better than 1,000 whole pages.

We trained Qwen2.5-VL-3B on growing random subsets of the training data and scored every
run on the same held-out test pages, which were never trained on. The scores are the
character error rate (CER): 0.05 means 5 wrong characters in 100, and lower is better.

| Experiment | Training data | Test set |
|---|---|---|
| **Spanish handwriting**, whole pages | CHURRO-DS (CODEA, ALDICAM, notarial records, ...) | 60 CHURRO dev/test pages |
| **English print**, whole pages (books, newspapers) | CHURRO-DS | 60 CHURRO dev/test pages |
| **Medieval French manuscripts**, single lines | CREMMA Medieval (HTR-United, ALTO) | 836 lines from held-out pages |

![Median character error rate against the number of training pages or lines, for Spanish handwriting, English print and medieval French lines. Every curve falls as data grows; lines fall fastest.](../img/learning_curves.png#only-light)
![Median character error rate against the number of training pages or lines, for Spanish handwriting, English print and medieval French lines. Every curve falls as data grows; lines fall fastest.](../img/learning_curves_dark.png#only-dark)

## Rules of thumb

| Your material | Untuned model | After fine-tuning (median CER) | Training time, 1 A100 |
|---|---|---|---|
| Printed pages | already good: 4% | 50 pages: 2.8% · 250: 1.5% · 500: 1.1%, then flat | 5–45 min |
| Handwritten pages | poor: 49% | 100 pages: 35% · 250: 27% · 1,000: 24% | 10–90 min |
| Manuscript **lines** (ALTO/PAGE) | poor: 31% | 250 lines: 16% · 1,000: 10.5% · 5,000: 6% · 10,000: 4% | 3–155 min |

The table gives the median page or line: half the pages did better, half worse. The full results are in [`experiments/results.csv`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/results.csv).

What this means in practice:

1. **Transcribe and train on lines if you can.** In eScriptorium or Transkribus the
   lines are already segmented. 1,000 lines (about 35 pages) gave a median CER of
   10.5% on medieval manuscripts. On Spanish handwriting, 1,000 whole pages gave 24%.
   These are different collections, so this is not a controlled comparison, but
   the gap is large. Line-level training gives the model one small, clear task per example.
2. **Check for a specialist model first** (see also [Which model?](choosing-a-model.md)). If your language and period are in
   CHURRO-DS, `stanford-oval/churro-3B` starts at a median CER of 17% on Spanish
   handwriting. That is better than Qwen2.5-VL-3B fine-tuned on 1,000 pages. Fine-tuning
   CHURRO-3B on 100 more pages of the same kind of material did not improve it. Use
   your own pages to adapt it to a hand or collection that CHURRO doesn't cover: on
   [Dutch archival pages](../case-studies/dutch-archives.md), 500 pages cut its median
   error from 0.21 to 0.13, and all 844 pages to 0.12 (100 pages helped little; use
   learning rate `5e-4` with few pages).
3. **Print needs little data.** A general model already reads clean print well. About
   250 pages takes most of what fine-tuning can add (spelling conventions, long s, layout).
4. **More data keeps helping for handwriting and lines.** Nothing leveled off by
   1,000 pages or 10,000 lines. Each doubling of the data cut the line error rate by
   about a fifth (corpus CER 0.20 → 0.16 → 0.13 → 0.10 → 0.08 at 250, 500, 1,000, 2,500, 5,000
   lines, and 0.065 at 10,000).
5. **Random variation is small.** Three different random subsets of the same size
   differed by less than 0.01 CER for lines, and by up to 0.07 (median) for 50
   handwritten pages. Differences larger than that are real.
6. **Use `retry_loops`.** Whole-page models sometimes repeat a phrase until they run out
   of tokens. This happened on about 1 in 5 Spanish pages, both before and after
   fine-tuning, and on about 1 in 8 English pages. It hardly moves the median, but it
   ruins those pages. `predict: {retry_loops: {no_repeat_ngram_size: 12}}` halved the loops
   for fine-tuned Qwen models, and cut CHURRO-3B's from 5 to 0 (untuned) and 6 to 1 (fine-tuned).
   CHURRO-3B's corpus CER fell from 0.38 to 0.27, with the median unchanged (see [Check transcriptions without ground truth](../using-models.md#check-transcriptions-without-ground-truth-optional)).

## Time and GPU

| | Whole pages | Lines |
|---|---|---|
| Training, per example per epoch | ~1.8 s | ~0.26 s |
| 3 epochs on 1,000 examples | ~90 min | ~13 min |
| Transcribing, per example | 10–60 s (batch 4) | ~0.25 s (batch 32) |
| Peak GPU memory (LoRA, bf16) | 11–21 GB | 11–13 GB |

The memory figures mean that a 40 GB A100 is enough for 3B models. A 40 GB MIG
slice should also be enough for one-GPU jobs (not tested). Times are for Qwen2.5-VL-3B
with images of at most 1,536 px, LoRA r=16 and 3 epochs; larger models take longer. Page
transcription time depends on how much text is on the page: loops and long
newspaper pages take longest. The whole experiment (35 runs, plus the extra
decoding and checking runs) used about 29 A100-hours. To reproduce or extend
it, see `experiments/learning_curves.py`.

The curves use Qwen2.5-VL-3B. The example configs now use Qwen3-VL-8B, which reads better
untrained and ends up at about the same place after training (on 1,000 medieval lines,
CER 0.108 against 0.103; see [Which model?](choosing-a-model.md)). On lines, the 8B trained
at about 0.2 s per line per epoch on an A100, a little faster than the table above.

## Caveats

- One random subset per size above 100 examples. Repeated runs at 50–500 examples
  suggest the curves are stable, but single points can be off by a few points.
- The curves use one model (Qwen2.5-VL-3B), with the same settings at every size (LoRA r=16,
  learning rate 1e-4, 3 epochs), not tuned per size. Other models were compared at one
  size each ([Which model?](choosing-a-model.md)), with one seed.
- In that comparison, the API models were told to output only the transcription (a system
  line the local models did not get). Untrained local models sometimes describe the image
  instead, which raises their error rate.
- CHURRO-3B was trained on CHURRO-DS's training split, which comes from the same
  collections as the test pages (but not the same pages). On a collection it has never
  seen, expect it to do worse than shown here.
- Long newspaper pages (up to 38,000 characters) don't fit in `max_new_tokens: 2048`.
  On the English test set, the corpus CER is therefore about 0.6 for every model. Medians,
  and the "fit" columns in `results.csv` (pages under 5,000 characters), avoid this.
- CER here is case- and whitespace-sensitive. NLS (in `results.csv`, as reported by
  CHURRO) ignores both.
- **How you split matters as much as how much you train.** A random split puts pages of the
  same document, hand or volume on both sides, and scores look better than they will be on
  new material. On one classification task, the same baseline model scored 22 F1 points
  higher on a random split than on a split by source
  ([van Strien, May 2026](https://danielvanstrien.xyz/posts/2026/agent-race-traces/)). Our
  case studies split by inventory number, folder or manuscript where the data allows it.

## Next steps

- [Which model?](choosing-a-model.md) compares these results with bigger open models and
  commercial APIs.
- The [decision guide](decide.md) turns these numbers into a plan for your collection.
