---
use_cases: [N4]
---

# Icelandic in Fraktur: a printed book from 1834

Print is usually where general models need least help. Does that hold for a small
language set in an unusual typeface? We tested an Icelandic medical handbook printed in
Fraktur (blackletter), the typeface of German books of the time.

**In short:** untrained models read the Fraktur well but wrote modern spelling instead of
the spelling on the page. Fine-tuning on 179 pages, which took 11–16 minutes, brought the
error rate under 1 character in 100.

- **Data:** *Lækningabók fyrir almúga* (Jón Pétursson, Copenhagen 1834), transcribed page
  by page in [Lækningasafn](https://github.com/thorkellmani/Laekningasafn) (transcriptions
  CC0). The scans come from [Bækur.is](https://baekur.is); their reuse terms are not
  stated, so we kept them local and did not send them to API models.
- **Pages:** 221 pages with a transcription of the whole page: 42 from chapter 4 for
  testing, a contiguous block so that no test page sits next to a training page, and
  179 from the rest of the book for training. Rendered at 300 dpi.
- **Transcription:** diplomatic spelling (long s *ſ*, *ø*, *d* where modern Icelandic
  writes *ð*), running heads included, words broken across lines joined, line breaks
  not kept (paragraphs are one line).

Lower is better in every column. *Special letters wrong* is the share of the book's
spellings that modern Icelandic writes differently (*ſ*, *ø*, and *d* for *ð*) that the
model got wrong.

| Model | CER | median CER | special letters wrong | training time |
|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.103 | 0.103 | 86% | – |
| CHURRO-3B, untrained | 0.094 | 0.092 | 82% | – |
| Qwen3-VL-8B + 50 pages | 0.049 | 0.050 | 14% | 4 min |
| Qwen3-VL-8B + 179 pages | 0.008 | 0.008 | 2% | 11 min |
| **CHURRO-3B + 179 pages** | **0.006** | **0.003** | **2%** | 16 min |

(On one A100; scoring the 42 test pages took 5–10 minutes. No page looped or was cut off.)

## What this shows

- **The untrained models read Fraktur well but modernize the spelling.** Most of their
  errors are not misreadings: Qwen3-VL-8B wrote none of the 2,359 long s on the test pages as *ſ*
  (it wrote *s* or *f*), wrote *ð* 403 times where the book prints *d*, and *ö* for *ø*.
  That is correct modern Icelandic and wrong as a transcription.
- **A small amount of training fixes it.** 50 pages halved the error; all 179 pages cut
  it by a factor of 13, to under 1 character in 100. After training, both models wrote
  2,355–2,357 of the 2,359 long s correctly.
- **Here the specialist and the general model end up level.** CHURRO-3B starts slightly
  better and finishes slightly better, but either is good enough.
- **This is the [Old Norse](old-norse.md) lesson again, for print:** what fine-tuning adds
  is *your* transcription conventions. If you want modernized text, an untrained model
  may already give it to you; if you want the page as printed, train on a few dozen pages.

## Reproduce it

The runner is
[`experiments/icelandic_print.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/icelandic_print.py).
It builds the page set from the Lækningasafn transcriptions and the book's PDF, and keeps
only pages that begin and end in one transcription file.
