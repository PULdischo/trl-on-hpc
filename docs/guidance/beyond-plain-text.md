---
use_cases: [N7]
---

# Beyond plain text: what fine-tuning changes

Vision-language models do more than transcribe. Asked the right way, they return JSON fields,
HTML tables and Markdown, and answer questions about a page or a chart. The rest of this guide
fine-tunes them for one thing: plain-text transcription of your material. Does that cost the
other abilities? And when you need structured output from your own documents, is a prompt
enough, or does it take training?

This page answers the first question with our own measurements, and will grow as we test the
second.

**In short:**

- **LoRA fine-tuning for transcription, at the usual learning rate (1e-4), kept the other
  abilities.** Reading receipts into JSON, tables into HTML, and answering questions about
  documents and charts moved by a few points at most.
- **A higher learning rate (5e-4) erased them.** The same 844 pages at 5e-4 left a model that
  could no longer produce JSON or tables at all. At 1e-4 they came back, at a small cost in
  transcription accuracy.
- **A fine-tuned model may answer in its trained format whatever you ask, on the kind of page
  it was trained on.** Asked for JSON, three of our models transcribed plain text instead on
  most of their own pages, while giving JSON on other pages. Test the format you need, on
  your own pages, after training.
- **Forcing the format brings back much of a forgotten ability, but not all of it, and not on
  the model's own pages.** With the output constrained to the format, the model trained at
  5e-4 read receipts again (field F1 0.005 → 0.50, base 0.70). On its own Dutch pages, forced
  into JSON, its error rate tripled.
- **Fine-tuning can teach structured reading.** On printed forms from the
  [GAM case files](../case-studies/gam.md#reading-the-forms), training on 3,089 pages raised
  the share of questions whose marked options were read exactly right from 31% to 73%.
- **Fine-tuning can narrow transcription too.** Some fine-tuned models read other material
  worse than before; one read it better.

## How we tested

We took 11 models: three base models (Qwen2.5-VL-3B, Qwen3-VL-8B and CHURRO-3B) and eight
LoRA adapters we had trained for the case studies. On each we ran the same battery, with no
further training:

| Task | Data (public) | Measure |
|---|---|---|
| Receipts → JSON (items, counts, prices, total) | 100 receipts from [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) test | field F1 |
| Table image → HTML | 100 tables from [PubTabNet](https://huggingface.co/datasets/apoidea/pubtabnet-html) validation | TEDS (tree-edit similarity, 0–1) |
| Questions about documents | 100 questions from [DocVQA](https://huggingface.co/datasets/HuggingFaceM4/DocumentVQA) validation | ANLS |
| Questions about charts | 100 human-written questions from [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) test | relaxed match |
| Own pages, plain text | 30 test pages from each adapter's own case study | CER |
| Own pages, JSON | the same pages, asked for `{"lines": [...]}` | valid JSON; CER of the text inside; share that ignored the request |

No constrained decoding: the model had to produce the format from the prompt alone.

## Results

| Model | Receipts → JSON | Tables → HTML | Document questions | Chart questions |
|---|---|---|---|---|
| Qwen2.5-VL-3B, base | 0.80 | 0.60 | 0.95 | 0.66 |
| + Spanish handwriting, English print, or 10,000 medieval French lines | 0.77–0.79 | 0.54–0.66 | 0.95 | 0.66–0.68 |
| Qwen3-VL-8B, base | 0.83 | 0.78 | 0.98 | 0.72 |
| + Dutch archive, Icelandic print, or Old Norse lines | 0.76–0.82 | 0.73–0.79 | 0.98 | 0.73–0.75 |
| CHURRO-3B, base | 0.70 | 0.59 | 0.94 | 0.70 |
| + Icelandic print, learning rate 1e-4 | 0.70 | 0.54 | 0.94 | 0.71 |
| + 844 Dutch archive pages, learning rate 1e-4 | 0.70 | 0.44 | 0.93 | 0.72 |
| **+ the same 844 pages, learning rate 5e-4** | **0.005** | **0.00** | **0.67** | 0.68 |

Higher is better. 100 items per task, so differences of a few points are noise. Up to a fifth
of the table answers reached the 2,048-token limit, which lowers every model's table score.

## What this shows

- **At the usual learning rate, other abilities survived.** Every adapter trained at 1e-4 kept
  its base model's scores on document and chart questions, and stayed within a few points on
  receipts and tables. The largest drop was the 8B trained on Old Norse lines (receipts
  0.83 → 0.76, tables 0.78 → 0.73). Fine-tuning a LoRA adapter for transcription does not
  ruin a model for other uses.
- **The learning rate decided whether the model forgot.** CHURRO-3B trained on 844 Dutch pages
  at 5e-4 could no longer read a receipt into JSON (field F1 0.70 → 0.005) or a table into
  HTML (0.59 → 0), and answered document questions worse (0.94 → 0.67). The same pages at 1e-4
  kept receipts and document questions at the base level and most of the table score. The
  cost was small: on its own Dutch test pages, CER 0.22 instead of 0.20. In the
  [Dutch archives case study](../case-studies/dutch-archives.md) the higher rate helped
  transcription with few pages, so the choice is a trade-off. If you will use the model for
  anything but transcription, keep the rate at 1e-4.
- **On their own kind of page, some models answer in their trained format whatever you ask.**
  Asked for JSON, the 3B trained on 10,000 medieval French lines returned plain text on 83%
  of medieval French lines, but valid JSON on most other pages. Both Dutch CHURRO adapters,
  at either learning rate, did the same on 93–100% of pages; the Icelandic CHURRO adapter on
  0–3%. Where they did give JSON, the text inside was as accurate as in plain text (the
  Icelandic 8B: CER 0.018 in JSON, 0.008 in plain text).
- **Fine-tuning can narrow transcription.** The model trained on medieval French lines read
  Spanish handwriting worse (CER 0.52 → 0.74), and the 8B trained on Icelandic print read the
  Dutch pages worse (0.55 → 0.78). The model trained on English print read Spanish
  handwriting better (0.52 → 0.41). This matches the
  [Dutch archives case study](../case-studies/dutch-archives.md#does-a-model-trained-on-one-archive-read-another):
  test a fine-tuned model on the material you will use it on.

## What to do

1. **Keep the learning rate at 1e-4** unless you only need transcription and have tested a
   higher one.
2. **If you need other output from the same model, test it after training,** on your own pages
   and in the format you need. A model that ignores the request on your pages may need
   training examples in that format too.
3. **For structured output, constrain the format** (a JSON schema or grammar, in vLLM or with
   [xgrammar](https://github.com/mlc-ai/xgrammar) in Transformers). For a model that already
   follows the prompt it costs nothing; for one that does not, it rescues the format, though
   not always the content.
4. **To get structured output from your own documents, train on examples of it.** Prompting
   alone got the form layout right but the marks wrong; a few thousand examples fixed most of
   the marks.

## Forcing the format

We ran the format tasks again with the output constrained: a JSON schema for receipts and for
the own-page JSON, and a grammar for HTML tables, enforced with xgrammar during generation.
The model could then write only output in the format, and invalid answers came only from
reaching the token limit.

| Model | Receipts → JSON, prompt only / constrained | Tables → HTML, prompt only / constrained |
|---|---|---|
| Qwen3-VL-8B, base and three adapters | 0.76–0.83 / 0.76–0.83 | 0.73–0.79 / 0.71–0.80 |
| Qwen2.5-VL-3B, base and three adapters | 0.77–0.80 / 0.77–0.80 | 0.54–0.66 / 0.62–0.67 |
| CHURRO-3B, base | 0.70 / 0.69 | 0.59 / 0.69 |
| CHURRO-3B + 844 Dutch pages, 1e-4 | 0.70 / 0.69 | 0.44 / 0.71 |
| CHURRO-3B + 844 Dutch pages, 5e-4 | 0.005 / 0.50 | 0.00 / 0.60 |

- **Models that already follow the format gain nothing,** as expected; Qwen3-VL-8B's scores moved
  by at most two points.
- **Constraining helped where answers went astray:** the CHURRO models' table scores rose
  by 10–27 points, mostly because fewer answers ran on to the token limit.
- **It brought back much of what the 5e-4 model had lost,** but its receipts stayed well below the
  base model's (0.50 vs 0.70). The high learning rate damaged the format most, but also the
  reading.
- **On the model's own kind of page, constraining did not help.** The Dutch CHURRO adapters,
  which answer Dutch pages in plain text whatever the prompt, were forced into JSON: their
  error rate on those pages rose from 0.23–0.25 to 0.73–0.78, and two-thirds of the answers
  ran to the token limit. A model that has learned one output for a kind of page needs
  training examples of the other output, not a constraint.

## Still to test

- **Classifying pages and documents** with a small model trained on a large model's labels.
- **Extraction in one step or two:** from the image straight to JSON, or transcription first.

Reading forms is now in the [GAM case study](../case-studies/gam.md#reading-the-forms). Published
evidence so far is mixed: fine-tuning a small extraction model on about 430 library index
cards raised its field F1 from 0.24 to 0.89
([van Strien, 2026](https://danielvanstrien.xyz/posts/2026/nuextract-index-cards/)), while in another of our projects fine-tuning
lowered the share of valid JSON from 97% to 89%. See also
[What the field has found](related-work.md).

The scripts are in
[`experiments/capability_retention.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/capability_retention.py);
the scores in `experiments/capability_retention.csv`.
