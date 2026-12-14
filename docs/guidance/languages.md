---
use_cases: [M4, M5, M8]
---

# Which languages have enough data?

Before you transcribe your own pages, check whether someone has already published
transcriptions in your language. Added to your own pages, they can cut the number you need
to transcribe, and a specialist model may already have been trained on them.

**In short:** 13 languages, most of them European, have more than 1,000 openly available
pages; 12 more have 250 or more. For other languages, plan to transcribe your own.

The table counts openly available training pages in CHURRO-DS and HTR-United, from
`python find_data.py --overview`. HTR-United line counts are converted to pages at about 30
lines per page. *Amount* follows the [learning curves](how-much-data.md): **plenty** (1,000+ pages) is enough
for a solid handwriting model, and **good** (250+) covers most of the gain for print, or
a useful head start for handwriting. 29 more languages have less ("some" or "little").
Run `find_data.py --overview` for the full list, or use the `find-training-data` skill
to look for a specific period, script or kind of document.

| language | handwriting pages | print pages | HTR-United lines | period | amount |
|---|---|---|---|---|---|
| French | 18,299 | 25,709 | 858,058 | 8th–21st c. | plenty |
| German | 7,829 | 24,200 | 221,377 | 8th–20th c. | plenty |
| Dutch | 19,899 | 2,956 | 467,768 | 8th–20th c. | plenty |
| Latin | 11,340 | 6,534 | 225,226 | 8th–20th c. | plenty |
| Spanish | 5,745 | 8,649 | 46,432 | 10th–20th c. | plenty |
| English | 6,713 | 2,850 | 100,517 | 15th–20th c. | plenty |
| Chinese | 5,095 | 6 | 1,248 | 13th–20th c. | plenty |
| Czech | 122 | 3,129 | 1,314 | 15th–20th c. | plenty |
| Arabic | 2,922 | 0 | 13,974 | 12th–20th c. | plenty |
| Polish | 0 | 2,765 | 1,314 | 17th–20th c. | plenty |
| Japanese | 832 | 1,894 | 0 | 19th c. | plenty |
| Slovenian | 0 | 2,663 | 0 | 19th c. | plenty |
| Italian | 629 | 934 | 16,998 | 11th–20th c. | plenty |
| Greek | 685 | 137 | 11,568 | 9th–20th c. | good |
| Swedish | 499 | 210 | 213 | 10th–19th c. | good |
| Bulgarian | 0 | 677 | 0 | 19th c. | good |
| Sanskrit | 122 | 531 | 1,444 | 19th–20th c. | good |
| Portuguese | 145 | 493 | 18,374 | 13th–20th c. | good |
| Khmer | 562 | 0 | 0 | ? | good |
| Norwegian | 381 | 0 | 0 | 20th c. | good |
| Syriac | 362 | 0 | 20,705 | 11th–16th c. | good |
| Persian | 357 | 0 | 0 | ? | good |
| Vietnamese | 356 | 0 | 0 | 16th c. | good |
| Hebrew | 297 | 44 | 13,782 | 10th–19th c. | good |
| Finnish | 45 | 223 | 0 | 19th c. | good |

Historical varieties are counted under the modern language (Old French under French).
Periods are approximate. CHURRO-DS is for research use only; HTR-United datasets have
their own licenses. **Coptic, Icelandic and Old Norse** have no data in either catalog. Data exists elsewhere:
for Old Norse, Bifrost and OICEN-HTR on Zenodo (see the [Old Norse case study](../case-studies/old-norse.md));
for printed Icelandic, transcribed 19th-century books on GitHub (see
[Icelandic in Fraktur](../case-studies/icelandic-print.md)). Searching Zenodo and GitHub
for "ground truth" and your language is worth a try.

How much a language's or script's data helps depends on the script. In our
[Arabic, Syriac and Chinese case study](../case-studies/non-latin-scripts.md), Qwen3-VL-8B
could read none of the three untrained; 400 columns of Syriac made it usable, while for
Arabic manuscripts CHURRO-3B, trained on CHURRO-DS, stayed ahead of 500 pages of training.

A language written in another language's script is harder still: the big models read
the script as the language it usually writes. On Aljamiado, Spanish in Arabic script,
the frontier models "corrected" lines toward standard Arabic and got about 4
characters in 10 wrong. 1,000 transcribed lines brought a fine-tuned model to 1 in 10
([Aljamiado case study](../case-studies/aljamiado.md)).

## Next steps

- Run `python find_data.py --language <yours>` to see what fits your period and kind of
  document, and [combine it with your own pages](../data.md#combine-sources).
- If CHURRO-DS covers your language, try the CHURRO-3B model before training anything
  ([Which model?](choosing-a-model.md)).
