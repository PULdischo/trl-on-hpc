---
use_cases: [M5, M9]
---

# Aljamiado: Spanish in Arabic script

Aljamiado is Spanish, or another Ibero-Romance language, written in Arabic script. It was
used by Muslims in Spain from the 15th to the early 17th century. The script is Arabic, but the
language is not, and the manuscripts use their own letter forms and many vowel marks.
How does a model read a language written in another language's script, and how much
training does it need?

**In short:** untrained, Qwen3-VL-8B got most of each line wrong (CER 0.64). The
frontier models did better but still got about 4 characters in 10 wrong (0.39–0.41).
1,000 transcribed lines, 30 minutes of training, brought the error to 0.10. 8,000 lines
brought it to 0.05. All of these results are on four manuscripts that no model was
trained on.

- **Data:** [IRHAS](https://zenodo.org/records/21824878), Ibero-Romance Handwriting in
  Arabic Script: 22 extracts from 19 manuscripts, dated 1400–1610, transcribed line by
  line in eScriptorium (ALTO XML). The Zenodo record gives the license as CC BY-NC-SA 4.0
  and the files as CC BY-SA 4.0. We follow the stricter of the two.
- **Testing:** the dataset's own test fold. It has 4 manuscripts: two treatises, a
  narrative and a poem, from Cambridge University Library and the Biblioteca Nacional de
  España. That makes 75 pages and 2,111 lines.
- **Training:** lines from the other 18 extracts (405 pages, 8,317 lines).

CER is the character error rate: 0.05 means one character in 20 is wrong, and lower is
better. The transcriptions keep the vowel marks, so a missing or wrong mark counts as an
error. Vowel marks are 41% of the characters.

## Results

All 2,111 test lines, Qwen3-VL-8B:

| Training | CER | median line | lines > 0.5 wrong | training time |
|---|---|---|---|---|
| none | 0.644 | 0.586 | 1,571 | |
| 1,000 lines | 0.103 | 0.087 | 33 | 30 min |
| **8,000 lines** | **0.054** | **0.041** | **22** | 4 h 10 min |

Training ran for 3 epochs on one A100, at about 0.6 seconds per line per epoch.
Transcribing took 0.4 seconds per line.

The frontier models read a random 300 of the test lines. Here are the results on those
same 300 lines:

| Model | CER | without vowel marks | letters only |
|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.628 | 0.569 | 0.548 |
| GPT-6.2 | 0.385 | 0.369 | 0.332 |
| Claude Opus 5.5 | 0.394 | 0.339 | 0.294 |
| Gemini 3.1 Pro | 0.408 | 0.371 | 0.330 |
| Qwen3-VL-8B + 1,000 lines | 0.103 | 0.107 | 0.074 |
| **Qwen3-VL-8B + 8,000 lines** | **0.055** | **0.060** | **0.035** |

The three columns score the same answers in three ways:

- **CER** compares the answer with the transcription as it is.
- **Without vowel marks** removes the vowel marks from both texts first.
- **Letters only** also removes spaces and punctuation, and counts different forms of
  one letter as the same letter. Examples: the Maghrebi *fāʾ* (ڢ) and the standard *fāʾ*
  (ف); the forms of *alif* with *hamza*.

(Frontier models through the Princeton AI Sandbox, December 2026, without examples in the
prompt. Claude stopped at the output limit on 8 lines, Gemini on 19.)

## What this shows

- **The frontier models read Aljamiado as Arabic.** They "correct" lines toward
  standard Arabic spelling. They write the standard *fāʾ* and *qāf* where the manuscripts
  use the Maghrebi forms (ڢ, ڧ), and they leave out or change vowel marks. When a line
  quotes the Qur'an, they write the standard Qur'anic text, not what the scribe wrote.
  One line reads *ڢَدْعَه به* in the manuscript; GPT-6.2 gave *فدعوه بها*.
- **Spelling conventions are only part of the frontier gap.** Ignoring vowel marks,
  letter forms, spaces and punctuation still leaves the frontier models at about 0.3,
  against 0.035 for the model trained on 8,000 lines. They misread the Spanish words as
  well as spelling them differently.
- **A thousand lines go a long way.** 1,000 lines, about 50 pages, cut the error from
  0.64 to 0.10. Eight times more data halved it again, but took eight times as long to
  train.
- **Training on the convention teaches the convention.** The trained models write the
  Maghrebi letters and the vowel marks as the transcribers did. If your edition uses
  different conventions, train on lines transcribed your way. See
  [Choose your transcription conventions](../guidance/conventions.md).

**Not yet tested:** whether a model trained only on Arabic-language manuscripts carries
over to Aljamiado; other languages in another script, such as Arabic in Syriac script
(Garshuni), for which we found no open training data; frontier models given examples in
the prompt.

## Reproduce it

The runner is
[`experiments/pilots.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/pilots.py)
(pilot `aljamiado_lines`). Download the data on the login node. Then build the split:
the folders of the four `Fold_5` manuscripts in `IRHAS_v1.csv` go in
`data/irhas/split/test/`, and the others in `split/train/`. Delete the
`__MACOSX` folder. Some file names contain spaces, so link or copy them with a script,
not a shell loop.

```bash
python fetch.py zenodo 21824878 data/irhas
python experiments/pilots.py configs aljamiado_lines
python experiments/pilots.py submit aljamiado_lines
python experiments/pilots.py collect
```

The frontier models were scored with
`python api_predict.py run experiments/configs/api_pilots/aljamiado_lines/test.yaml --limit aljamiado_lines=300`
and one `--model` per model.
