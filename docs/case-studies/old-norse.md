---
use_cases: [M1, M9, N4]
---

# Old Norse manuscripts from 8 transcribed pages

Can a few transcribed pages teach a model a script and a set of conventions it has never
seen? We used [Bifrost](https://zenodo.org/records/15366896) (CC BY 4.0), which has
lines from medieval Icelandic manuscripts in a strictly diplomatic transcription:
abbreviation marks, MUFI letters such as ꝼ ꝛ ⁊, and private-use characters.

**In short:** 8 transcribed pages (423 lines) were enough for Qwen3-VL-8B to beat every
frontier model, mostly by learning the special characters and abbreviation marks. More
lines from related transcriptions brought the error rate down to 0.10. A manuscript the
model had never seen remained about three times harder.

- **Training:** 423 lines from 8 pages of AM 242 fol and AM 334 fol.
- **Testing:** 212 lines from other pages of the same two manuscripts, and
  237 lines from two manuscripts never trained on (AM 132 fol, AM 519 a 4to).

CER is the character error rate: 0.10 means one character in ten is wrong, and lower is
better. *MUFI characters wrong* is the share of special characters
([MUFI](https://mufi.info) letters and abbreviation marks) the model got wrong.

| Model | CER | trained-on manuscripts | unseen manuscripts | MUFI characters wrong |
|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.43 | 0.42 | 0.43 | 100% |
| Frontier models, no examples | 0.30–0.35 | | | 85–99% |
| Frontier models, 3 example lines in the prompt | 0.23 | 0.21–0.22 | 0.23–0.24 | 69–76% |
| Qwen3-VL-8B + 100 lines | 0.46–0.50 | | | 99% |
| Qwen3-VL-8B + 200 lines | 0.28 | 0.26 | 0.31 | 67% |
| Qwen3-VL-8B + 423 lines, 3 epochs | 0.19 | 0.15 | 0.24 | 37% |
| Qwen3-VL-8B + 423 lines, 6 epochs | 0.16 | 0.10 | 0.21 | 21% |
| Qwen3-VL-8B + 423 lines, 10 epochs | 0.14 | 0.09 | 0.20 | 19% |
| Qwen3-VL-8B + 423 lines + 2,363 OICEN-HTR lines of AM 519 a 4to, 3 epochs | 0.12 | 0.09 | 0.15\* | 18% |
| **… + 3,784 OICEN-HTR lines of Codex Wormianus (AM 242 fol), 3 epochs** | **0.10** | **0.05** | **0.14**\* | **13%** |

\* AM 519 a 4to is no longer unseen in these runs: other pages of it were trained on. On AM 132 fol, still unseen, CER fell from 0.28 to 0.21, and to 0.19 with Codex Wormianus.

## What this shows

- **Unusual conventions are where fine-tuning pays off.** Eight pages were
  enough to beat every frontier model, also on manuscripts never trained on.
  The difference is mostly in special characters and abbreviation marks,
  which three examples in a prompt can't teach.
- **Below about 200 lines, training can make things worse.** At 100 lines
  the model began to imitate the conventions without being able to read them.
- **With little data, train longer.** 6 epochs instead of 3 cut errors by a
  fifth; 8 and 10 epochs helped only a little more (0.152, 0.144). Use
  `num_train_epochs: 6` to `10` when you have fewer than about 500 lines.
  Beyond that, more transcribed lines help more than more epochs.
- **More lines from a related source beat more epochs.** OICEN-HTR transcribes
  AM 519 a 4to with different letter conventions; mapped to Bifrost's with
  `char_map` and added to the 423 lines, its 2,363 lines cut AM 519 errors from
  0.18 to 0.08 in 3 epochs, and also helped the manuscript neither source
  covers (AM 132 fol: 0.28 to 0.21).
- **More pages of a manuscript you already have still help.** Codex Wormianus
  (AM 242 fol) is one of the two Bifrost training manuscripts; 3,784 more of its
  lines from OICEN-HTR roughly halved errors on its own test pages (0.087 to 0.053)
  and helped a little elsewhere (AM 132 fol: 0.21 to 0.19). The price: those lines
  come from 8,000-px scans, and training took 9 hours.
- **A large unseen manuscript is still much harder.** On 2,000 lines of
  Möðruvallabók (AM 132 fol) transcribed by OICEN-HTR, the untrained model scored
  0.54, the model trained on Bifrost and AM 519 0.33, and the one also trained on
  Codex Wormianus 0.31. These are higher than the Bifrost scores for the same
  manuscript partly because OICEN-HTR's conventions only partly match Bifrost's
  after `char_map`; compare the runs with each other, not with the table above.
- **Related material helps only alongside your own lines.** 1,000 medieval
  French lines (CREMMA) taught none of the Old Norse letters. Added to the
  423 Bifrost lines, they helped about as much as 3 more epochs did.
- **High-resolution scans make line training slow.** Bifrost's 4,500-px pages
  took about 1.4 s per line per epoch, against 0.2 s for CREMMA. Set
  `max_image_size` (e.g. 1536) if your images are that large.

## Reproduce it

Printed Icelandic has its own [case study](icelandic-print.md). OICEN-HTR's
transcriptions were matched to handrit.is images with `python handrit.py align`;
those images have no published license, so they are not redistributed here.
Details are in
`experiments/CASE_STUDIES_PLAN.md`; the runner is `experiments/icelandic.py`, and
`python analysis.py <predictions.jsonl>` breaks errors down by kind of character.
