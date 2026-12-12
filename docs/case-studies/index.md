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
| [Vision or language?](vision-or-language.md) | medieval French, Old Norse, German Kurrent, Syriac lines | which part of the model to train for an unfamiliar script or language; should the default train the whole vision tower? | lines done; page check running |

The design of each study, and the runs behind it, are in
[`experiments/CASE_STUDIES_PLAN.md`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/CASE_STUDIES_PLAN.md).
