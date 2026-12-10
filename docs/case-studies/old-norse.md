# Old Norse manuscripts from 8 transcribed pages

Can a few transcribed pages teach a model a script and a set of conventions it has never
seen? We used [Bifrost](https://zenodo.org/records/15366896) (CC BY 4.0), which has
lines from medieval Icelandic manuscripts in a strictly diplomatic transcription:
abbreviation marks, MUFI letters such as ꝼ ꝛ ⁊, and private-use characters.

- **Training:** 423 lines from 8 pages of AM 242 fol and AM 334 fol.
- **Testing:** 212 lines from other pages of the same two manuscripts, and
  237 lines from two manuscripts never trained on (AM 132 fol, AM 519 a 4to).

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
| **Qwen3-VL-8B + 423 lines + 2,363 OICEN-HTR lines of AM 519 a 4to, 3 epochs** | **0.12** | **0.09** | **0.15**\* | **18%** |

\* AM 519 a 4to is no longer unseen in this run: other pages of it were trained on. On AM 132 fol, still unseen, CER fell from 0.28 to 0.21.

**What this shows:**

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
- **Related material helps only alongside your own lines.** 1,000 medieval
  French lines (CREMMA) taught none of the Old Norse letters. Added to the
  423 Bifrost lines, they helped about as much as 3 more epochs did.
- **High-resolution scans make line training slow.** Bifrost's 4,500-px pages
  took about 1.4 s per line per epoch, against 0.2 s for CREMMA. Set
  `max_image_size` (e.g. 1536) if your images are that large.

Details and next steps (more OICEN-HTR manuscripts, and printed Icelandic) are in
`experiments/CASE_STUDIES_PLAN.md`; the runner is `experiments/icelandic.py`, and
`python analysis.py <predictions.jsonl>` breaks errors down by kind of character.
