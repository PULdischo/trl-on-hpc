# Case studies

Each case study takes one kind of collection and asks a practical question: how far a
small amount of your own transcription gets you, compared with untrained, specialist
and frontier models, and what related data adds. Every number is measured on held-out
pages or lines that were never trained on.

| Case study | Material | Question | Status |
|---|---|---|---|
| [Old Norse manuscripts](old-norse.md) | medieval Icelandic manuscripts, diplomatic transcription (Bifrost, OICEN-HTR) | can 8 transcribed pages teach unseen conventions? | done |
| [Dutch archives](dutch-archives.md) | 17th–18th-century Dutch archival handwriting (States General) | general model vs specialist (CHURRO-3B) vs adding public data, on whole pages; does it carry over to other archives? | done |
| [Icelandic in Fraktur](icelandic-print.md) | a printed book from 1834 | does print need fine-tuning? | done |
| [Arabic, Syriac and Chinese handwriting](non-latin-scripts.md) | manuscripts in scripts general models read poorly: Syriac columns, Arabic and Chinese pages (CHURRO-DS) | how much training does an unfamiliar script take, and does a specialist beat it? | done |
| [Historical newspapers](newspapers.md) | French newspapers, 18th–early 20th century (NewsEye) | whole pages or regions; a small OCR model, a fine-tuned model and frontier models | done |
| [Aljamiado](aljamiado.md) | Spanish in Arabic script, 15th–17th-century manuscripts (IRHAS) | how well do models read a language written in another language's script, and how much training does it take? | done |
| [English handwriting](english-cursive.md) | letters and ships' logbooks, 1876–1919 (CHURRO-DS) | is a frontier model enough for a language it knows well? which models make plausible-word substitutions? | done |
| [Printed Arabic books](arabic-print.md) | Arabic book pages, scanned and digital (Misraj-DocOCR) | which models read Arabic print, and does fine-tuning on 127 pages close the gap? | done |
| [Human rights case files (GAM)](gam.md) | Guatemalan case files, 1960–2010: forms, letters, testimony, corrected by volunteers | can a few hundred corrected pages teach the volunteers' conventions, and can an 8B model match the 27B in use? | done |
| [Vision or language?](vision-or-language.md) | medieval French, Old Norse, German Kurrent, Syriac lines | which part of the model to train for an unfamiliar script or language; should the default train the whole vision tower? | done |

The design of each study, and the runs behind it, are in
[`experiments/CASE_STUDIES_PLAN.md`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/CASE_STUDIES_PLAN.md).
