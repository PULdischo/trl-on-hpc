---
use_cases: [M3]
---

# English handwriting: letters and logbooks, 1876–1919

The big models read modern English well. Is that enough for 19th- and early
20th-century letters and notebooks, or does a fine-tuned model still help? And when the
models get a word wrong, is it a word a reader would notice?

**In short:** the frontier models read most pages well (median CER 0.05–0.07). Their
worst pages were printed logbook forms filled in by hand, where they read the
columns in a different order from the transcription. Qwen3-VL-8B, untrained, sometimes got
stuck repeating itself. 100 training pages did not cure that, but 500 did: that model
had the best average (0.17) and was clearly best on the logbooks, though its typical page
was still worse than the frontier models'. The frontier models also made the fewest
plausible-word substitutions.

- **Data:** four English handwriting collections in
  [CHURRO-DS](https://huggingface.co/datasets/stanford-oval/churro-dataset) (research use
  only), whole pages:
    - ships' logbooks, including the USS *Jeannette*'s Arctic voyage (1879–81)
    - letters to and from the Jewish Consumptives' Relief Society, a Denver tuberculosis
      sanatorium, 1909–1919
    - letters of the botanist Joseph Hooker, 1876–1905
    - letters from the Stanford University archives, 1905
- **Testing:** the dataset's dev and test pages for these collections. That is 31 pages,
  7 or 8 from each collection, with a median of 600 characters.
- **Training:** 100 or 500 pages, drawn at random from the 2,764 other pages of the same
  collections.

CER is the character error rate: 0.05 means one character in 20 is wrong, and lower is
better.

## Results

All 31 test pages. CER is given overall, as the median page, and for three of the
collections:

| Model | CER | median page | logbooks | Hooker | sanatorium |
|---|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.730 | 0.205 | 0.545 | 1.811 | 0.104 |
| Qwen3-VL-8B + 100 pages | 0.683 | 0.203 | 0.689 | 1.270 | 0.101 |
| CHURRO-3B | 0.245 | 0.116 | 0.372 | 0.173 | 0.068 |
| Claude Opus 5.5 | 0.194 | 0.073 | 0.288 | 0.082 | 0.164 |
| Gemini 3.1 Pro | 0.210 | **0.050** | 0.355 | 0.079 | 0.047 |
| GPT-6.2 | 0.173 | 0.056 | 0.290 | **0.075** | **0.047** |
| **Qwen3-VL-8B + 500 pages** | **0.166** | 0.133 | **0.208** | 0.198 | 0.074 |

A CER above 1 means the answer was much longer than the page: the model repeated
itself. One of the untrained model's answers ran to more than twice the length of its
page; set aside, its CER is 0.40.

Training took 6 minutes for 100 pages and 33 minutes for 500, on one A100. The 500-page
model took 12 seconds a page to transcribe.

(Frontier models through the Princeton AI Sandbox, December 2026, without examples in
the prompt.) CHURRO-3B was trained on other pages of these same collections, so its
result here is better than you should expect on your own material.

## Plausible-word substitutions

CER treats all errors alike. But a model that writes *house* for *horse* makes a
different kind of error from one that writes *hcrse*: the first reads naturally and
can slip past someone checking the transcription. We counted such substitutions with
[misnomer](https://github.com/apjanco/misnomer). It aligns each answer with the
transcription word by word. It marks a substituted word SEMANTIC when the wrong word is
close in meaning to the right one, and OBVIOUS when it is not.

On whole pages, a different reading order also produces substitutions: words end up
paired with unrelated words. The *clear* column leaves those out. It keeps a SEMANTIC
substitution only if it is not part of a run of three or more, and it drops pairs that
differ only in case or punctuation (*a.m* / *AM*).

| Model | semantic, per 1,000 words | clear, per 1,000 words | obvious, per 1,000 words |
|---|---|---|---|
| Qwen3-VL-8B, untrained | 93 | 42 | 17 |
| Qwen3-VL-8B + 100 pages | 102 | 45 | 23 |
| CHURRO-3B | 62 | 28 | 15 |
| Qwen3-VL-8B + 500 pages | 69 | 34 | 14 |
| Claude Opus 5.5 | 22 | 11 | 2 |
| Gemini 3.1 Pro | 28 | 13 | 3 |
| GPT-6.2 | 29 | 14 | 3 |

Here are some of the 500-page model's clear substitutions, as transcription → model:
*Miss* → *Mrs*, *getting* → *settling*, *cheery* → *charming*, *drawer* → *trunk*,
*floes* → *floor*.

The frontier models also corrected the writers' spelling: *intellegence* →
*intelligence*, *helpleess* → *helpless*.

The "clear" count still includes some pairs of unrelated words, so read it as a
comparison between models, not as an exact count.

## What this shows

- **For ordinary English handwriting, start with a frontier model.** If your material
  may go to an API, they read most letters with only a few errors per hundred
  characters. They also made the fewest plausible-word substitutions, which are the
  errors hardest to catch.
- **Forms and tables need care with every model.** On the logbooks, which are printed
  forms filled in by hand, the models read the columns in a different order from the
  transcription; the frontier models did worst there. Decide how you want such pages transcribed (by row, by column, as a
  table), and check the first few answers.
- **If you fine-tune, use hundreds of pages, not dozens.** 100 pages left the
  repetition loops in place; 500 removed them and gave the best average, mostly by
  doing better on the logbooks. If your material can't leave the cluster, 500 pages
  bring a local model close to the frontier models.
- **The frontier models silently correct misspellings.** They wrote the standard
  spelling where the writer misspelled a word. If you need the text exactly as written,
  check for this, or fine-tune (see
  [Choose your transcription conventions](../guidance/conventions.md)).

**Not yet tested:** pencil, drawings and pasted-in photographs, which none of these
collections has; notebooks and diaries as such; line-by-line transcription of the same
pages.

## Reproduce it

The runner is
[`experiments/pilots.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/pilots.py)
(pilot `en_cursive`). Download the data on the login node first:

```bash
python fetch.py config experiments/configs/pilots/en_base.yaml
python experiments/pilots.py configs en_cursive
python experiments/pilots.py submit en_cursive
python experiments/pilots.py collect
```

The frontier models were scored with
`python api_predict.py run experiments/configs/api_pilots/en_cursive/test.yaml`
and one `--model` per model. The substitutions were counted with
`sbatch experiments/semantic_errors.slurm <prediction files>`.
