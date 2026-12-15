---
use_cases: [N2, N4, N6]
---

# Fine-tuning and the kinds of errors

Character error rate (CER) counts how many characters are wrong. It does not say what
kind of mistake they are. A garbled word such as *tbe* for *the* is easy to spot when you
read the transcription. A real word in place of the right one, such as *February* for
*Rothbury*, reads as correct and gets past a reader. Vision-language models (VLMs) make
many mistakes of the second kind, because they have learned which words usually follow
which. Does fine-tuning reduce those mistakes, or only the visible ones? And does it change
how much of the page a model transcribes?

**In short:**

- **Fine-tuning reduced the errors that look correct, roughly in step with all other
  errors.** On medieval French lines they fell from 155 to 12.5 per 1,000 words as the
  training set grew from nothing to 10,000 lines; on Arabic book pages, they halved with
  50 training pages.
- **It did not make the remaining errors any less convincing.** The share of wrong words
  that a language model finds *more* likely than the right word stayed about the same
  before and after training. A fine-tuned model still replaces what is written with what is
  usual, only less often.
- **It removed most loops and invented answers.**
- **Whether it keeps your spelling conventions depends on the material.** On Spanish pages,
  fine-tuned models modernized old spellings four to eight times less often than frontier
  models. On medieval French lines they modernized more as they learned to read the script,
  within the range of the frontier models.
- **It changed how much of the page came back, in either direction.** Our fine-tunes on a
  few hundred pages left out fewer words. CHURRO-3B, a model fine-tuned on many collections,
  stopped early on a third of the pages, often after the first line. Error rates computed
  over what a model returned do not show this.

## Six kinds of errors

We used the taxonomy of [Haverals and Janco, "Not Flawless, but Good Enough:
Vision-Language Models and the Invisible Errors of Machine
Transcription"](https://anthology.ach.org/volumes/vol0007/not-flawless-but-good-enough-vision-language-models-and-the/)
(*Computational Humanities Research 2027*, Anthology of Computers and the Humanities 7,
339–355, CC BY 4.0). It sorts transcription errors into six kinds. The tool
[misnomer](https://github.com/apjanco/misnomer) counts them automatically.

| Kind | What it looks like | How misnomer finds it |
|---|---|---|
| **Garble** | a string that is not a word: *tbe*, *Ponsideration* | the wrong word is not in a dictionary |
| **Silent normalization** | old spelling modernized: *deuant* → *devant*, *duyzend* → *duizend*, *Deziembre* → *diciembre* | the two words differ only in historical spelling variants |
| **Fake authenticity** | modern text made to look old: long s or *u* for *v* where the source has none | the reverse of normalization |
| **Entity smoothing** | a rare name replaced by a common word or a famous name: *Rothbury* → *February*, *JDHooker* → *Huxley* | a substitution of a capitalized word inside a sentence |
| **Confabulated continuation** | text that is not on the page: a loop, a made-up paragraph, a different page | most of the answer does not align with the reference |
| **Semantic substitution** | a real, fitting word in place of the right one: *expended* → *evaporated*, *cheery* → *charming* | the wrong word is a real word, and nothing else explains the change |

The last two, together with entity smoothing, are what the article calls *invisible
errors*: the transcription reads well, so nobody notices. For each substitution, misnomer
also asks a small language model (Qwen2.5-0.5B) which of the two words it finds more likely
in context. An error that moves toward the more expected word is the model "correcting" the
document toward what documents usually say.

/// note | How we counted
- **Invisible substitutions per 1,000 words:** misnomer's SEMANTIC and OBVIOUS labels,
  divided by the number of words in the reference.
- **More expected:** the share of those substitutions where the small language model
  prefers the wrong word. We counted only pairs where the character alignment is reliable
  (anchor confidence of at least 0.25), as the article does.
- **Errors in the reference:** a substitution that at least half of the models on a dataset
  make, on the same word of the same page, is more likely an error in the reference. We set
  those aside, as the article does.
- **Pages that came back short or looped:** an answer with less than half the reference's
  words is counted as an omission (see [below](#omissions-the-error-you-cannot-see)). An
  answer more than twice as long as the reference is counted as a runaway. Both are left
  out of the per-word rates, because aligning a few words or a loop against a whole page
  produces meaningless substitutions.
- **Spelling profiles:** for historical material, we told misnomer which letter forms the
  transcriptions keep, so that a model writing *devant* for *deuant* is counted as
  modernizing, not as substituting a word. We used misnomer's `medieval-latin-script`
  profile (u/v, i/j, dotless ı, r rotunda, insular letters) for medieval French lines,
  Spanish and Dutch archival pages and CHURRO-DS pages, and its Fraktur profile for German.
  Newspaper regions, English letters and Arabic pages were scored without a profile.
- The code is `experiments/semantic_errors.py` (scoring, on a GPU) and
  `experiments/error_kinds.py` (the tables), with misnomer 0.1.2 as of December 2026.
///

## What fine-tuning changed

We scored the test items of our [learning curves](how-much-data.md), our [model
comparison](choosing-a-model.md) and two case studies: Qwen3-VL-8B before and after LoRA
fine-tuning, CHURRO-3B (a 3-billion-parameter model fine-tuned on historical documents) and
three frontier models with no examples. Lower is better in every column except *more
expected*, where lower means the errors are less fluent.

| Material | Model | Invisible errors per 1,000 words | More expected | Names swapped per 1,000 words | Garble per 1,000 words | Modernized spellings per 1,000 words | Words missing | Invented answers |
|---|---|---|---|---|---|---|---|---|
| **Medieval French lines** (CREMMA, 200 lines) | untrained | 155 | 76% | 0 | 364 | 1.6 | 7.5% | 8 |
| | +1,000 lines | 46 | 72% | 1.5 | 210 | 12.5 | 2.8% | 1 |
| | +10,000 lines | **12.5** | 77% | 0 | **92** | 25 | **2.0%** | 0 |
| | Claude Opus 5.5 | 52 | 74% | 1.5 | 169 | 19 | 3.4% | 0 |
| **French newspaper regions** (300 regions) | untrained | 5.4 | 67% | 0.5 | 6.6 | – | 1.5% | 1 |
| | +3,000 regions | 4.7 | 58% | 0.7 | 12.2 | – | 0.7% | 0 |
| | Claude Opus 5.5 | **0.8** | 75% | 0.1 | **1.9** | – | 0.7% | 1 |
| **English letters and logbooks** (31 pages) | untrained | 97 | 35% | 14.4 | 26 | – | 12.4% | 0 |
| | +500 pages | 72 | 39% | 9.3 | 17 | – | 3.5% | 0 |
| | CHURRO-3B | 68 | 45% | 8.8 | 21 | – | 8.6% | 0 |
| | Claude Opus 5.5 | **18** | 41% | **1.8** | **14** | – | **1.5%** | 0 |
| **Spanish handwriting** (60 pages) | untrained | 228 | 68% | 12.4 | 257 | 2.8 | 21.4% | 5 |
| | +250 pages | 103 | 70% | 6.5 | 283 | 2.4 | 9.0% | 1 |
| | +1,000 pages | 155 | 66% | 5.6 | 233 | 3.6 | 6.4% | 0 |
| | CHURRO-3B +100 pages | **54** | 69% | **2.5** | 204 | 8.7 | 7.5% | 0 |
| | GPT-6.2 | 77 | 75% | 3.9 | **173** | 18 | **1.7%** | 0 |
| **Dutch archive pages** (56 pages) | untrained | 148 | 69% | 15.9 | 179 | 0.2 | 7.6% | 3 |
| | +500 pages | 96 | 65% | 13.5 | 131 | 0.5 | 5.6% | 0 |
| | CHURRO-3B +500 pages | 57 | 62% | 8.1 | 115 | 1.3 | 4.3% | 0 |
| | GPT-6.2 | **40** | 71% | **5.8** | **71** | 3.0 | **1.6%** | 0 |
| **Arabic book pages** (100 pages) | untrained | 84 | 39% | – | 239 | – | 3.5% | 10 |
| | +50 pages | 42 | 43% | – | 91 | – | 2.8% | 0 |
| | +127 pages | 50 | 44% | – | 67 | – | **1.1%** | 0 |
| | PaddleOCR-VL | 42 | 31% | – | 48 | – | 2.9% | 0 |
| | Claude Opus 5.5 | **3.4** | 55% | – | **12** | – | 1.5% | 0 |

*Modernized spellings:* old letter forms written in their modern form (silent
normalization), counted only where we declared a spelling profile; – where we did not.
*Names:* – for Arabic, which has no capital letters to find them by. *Words missing:* the
share of reference words with no counterpart in the answer, over all items. *Invented
answers:* items where misnomer judged most of the answer unrelated to the page. The full table, with Gemini 3.1 Pro, GPT-6.2 and every training size, is
`experiments/error_kinds.csv`.

For comparison, the article measured 17 invisible errors per 1,000 words for untrained
Qwen3-VL-8B on modern English handwriting (IAM), with 44% of them toward the more expected
word. Across its VLMs, 41–54% were more expected; for Tesseract and Kraken, which have no
language model, 6–8%.

## What we found

**Fine-tuning reduced invisible errors about as much as it reduced other errors.** On
medieval lines they fell twelve times over, from 155 to 12.5 per 1,000 words, and the model
trained on 10,000 lines made fewer than any frontier model. On Arabic book pages they
halved with 50 training pages (84 → 42), though the frontier models made about ten times fewer
still (3–7 per 1,000 words). On the Dutch and English pages they fell by a quarter to a
third. On Spanish pages they halved with 250 training pages, then
rose again with more. These pages are hard to read and their transcriptions follow
several conventions, and the CER curve also stopped improving there (see [how much
data](how-much-data.md)).

**The errors that remain are just as convincing.** In every dataset, the share of
substitutions toward the more expected word stayed within a few points of where it
started: 76% → 77% on medieval lines, 68% → 66% on Spanish pages, 69% → 65% on Dutch pages,
39% → 44% on Arabic pages.
Fine-tuning taught the model to read the script better, so it substitutes less often; it
did not stop the model from preferring usual words when it does substitute. The frontier
models make the same kind of error at the same rate of plausibility.

**Fine-tuning on your own transcriptions can keep your spelling conventions, but not
always.** On Spanish pages, the fine-tuned models modernized 2.4 to 3.6 old spellings per
1,000 words, against 14 to 18 for the frontier models and 9 to 11 for CHURRO-3B: training on
the collection's own transcriptions taught them to keep its letter forms. On medieval
French lines the opposite happened. The untrained model rarely modernized, and garbled
more; as the model learned to read the script, it modernized more (1.6 → 12.5 → 25 per
1,000 words, as *uictorieuses* → *victorieuses* or *deuant* → *devant*), within the range of
the frontier models (10 for Gemini 3.1 Pro, 19 for Claude Opus 5.5, 38 for GPT-6.2). If you need a diplomatic transcription, count these
separately, as here, and check them.

**Names are still swapped after fine-tuning.** The rate fell (14.4 → 9.3 per 1,000 words on
English pages, 12.4 → 5.6 on Spanish pages), but a model trained on 500 English pages
still wrote *Huxley* for *JDHooker*, *Hale* for *Blace* and *Dunning* for *Duniway*. On
Dutch pages, CHURRO-3B trained on 500 pages wrote *Zeeland* for *Seelant* and *Eerste* for
*Extrs*. If names, places or dates are what you need from the documents, check them
against the image.

**Fine-tuning stopped most loops and invented answers.** Untrained Qwen3-VL-8B looped or
produced unrelated text on 18 medieval lines, 8 Spanish pages, 10 Dutch pages and 14
Arabic pages; after fine-tuning on the most data, on none, none, 4 and 2.

**The local models make fewer invisible errors where the reference text is clean and
printed.** On newspaper regions the rate is low for every model (under 7 per 1,000
words), and most disagreements with the reference were errors in the reference itself:
we set aside 726 shared pairs, many of them OCR errors in the transcription (see the
[newspaper case study](../case-studies/newspapers.md#errors-in-the-reference)).

## CHURRO-3B and its base model

CHURRO-3B is Qwen2.5-VL-3B fine-tuned on about 100,000 pages of historical documents in
46 languages. The authors of the article compared it with its base model on the CHURRO-DS
test pages in an unpublished follow-up. We scored their predictions for the seven European
languages in the same way as our own (360 pages), with the medieval profile (Fraktur for
German).

| Language | Invisible errors per 1,000 words, base → CHURRO-3B | Pages that came back with less than half the text | Words missing |
|---|---|---|---|
| English | 175 → 22 | 0 → 10 of 60 | 8% → 49% |
| French | 258 → 34 | 3 → 21 of 60 | 20% → 58% |
| German | 177 → 80 | 5 → 21 of 60 | 19% → 52% |
| Spanish | 75 → 19 | 0 → 9 of 60 | 8% → 22% |
| Dutch | 36 → 14 | 1 → 25 of 60 | 16% → 40% |
| Italian | 115 → 68 | 0 → 17 of 30 | 6% → 63% |
| Portuguese | 134 → 102 | 4 → 14 of 30 | 16% → 51% |
| **All seven** | | **13 → 117 of 360** | |

On the pages it did transcribe, CHURRO-3B made fewer invisible errors than its base model
in every language (eight times fewer in English and French, 1.3 to 4 times fewer in the
others), and looped less often (72 → 27 runaways). But on a
third of the pages it stopped early. Its short answers are not cut off at a length limit:
they range from one word to a few hundred, and many are only the page's heading or first
line (*Proheme*, *Augustus.*, *De saint Nicolas*). The share of substitutions toward the
more expected word did not change (54% → 57% in English, 53% → 54% in French).

## Omissions: the error you cannot see

A word that is left out cannot be wrong. Any rate computed over the words a model *did*
return gets better when the model returns less. Omission is the fourth way a transcription
can mislead you, after garble, substitution and invention, and it is the hardest to notice
because nothing on the page looks wrong. The article's sixth recommendation is to count
what did not come back.

What we saw:

- **Our fine-tunes increased coverage.** On Spanish pages, the share of reference words
  missing fell from 21% to 5–9%; on English letters, from 12% to 3.5%; on medieval lines,
  from 7.5% to 2%.
- **CHURRO-3B decreased it,** as the table above shows: from 6–20% to 22–63% of words
  missing.
- **A length limit can cause it.** Our English print pages were transcribed with
  `max_new_tokens: 2048`. Eleven of the 60 pages are dense pages of 1,600 to 6,800 words, and
  the answers were cut off: the local models left out about half the words of that test set,
  although their median CER is 2–3%. Set `max_new_tokens` well above the
  longest page you expect: about 1.5 tokens per word for English, more for other scripts.
  We left English print out of the error tables above for this reason.

Our CER counts every missing character as an error, so omissions do raise it. But an
average over pages can hide a few pages that came back nearly empty. Look at the pages
where the answer is much shorter than the reference, or, without a reference, much shorter
than the other pages.

## Check your own model

You need a prediction file from `predict.py` for your test set, made before and after
fine-tuning. misnomer is not in the `trl` environment; install it once, on the login node:

```bash
pip install "misnomer[model,gates] @ git+https://github.com/apjanco/misnomer.git"
```

Then score both files on a GPU. The job takes a few minutes for 60 pages. For languages
other than English, use the multilingual embedder and a dictionary for the garble check
(`es`, `fr`, `de`, `nl`, `it`, `pt`, and others that
[pyspellchecker](https://pypi.org/project/pyspellchecker/) supports):

```bash
sbatch experiments/semantic_errors.slurm predictions/before.jsonl predictions/after.jsonl
sbatch experiments/semantic_errors.slurm --multilingual --dictionary es --tradition medieval-latin-script predictions/before.jsonl predictions/after.jsonl
```

`--tradition` names the letter forms your transcriptions keep (see [below](#what-misnomer-can-and-cannot-tell-you)).
Leave it out for modern material.

Each file gets a `<file>.misnomer.json` next to it. Compare them with:

```bash
python experiments/error_kinds.py predictions/before.misnomer.json predictions/after.misnomer.json
```

You should see one row per file, with the columns of the table above. With fewer than four
files, errors in the reference cannot be told apart from model errors. Before you rely on
the counts, read [what misnomer can and cannot tell
you](#what-misnomer-can-and-cannot-tell-you).

## What misnomer can and cannot tell you

misnomer was designed and tested on single lines. On whole pages, many languages and
long documents, we ran into problems that change the numbers. Some our scripts handle for
you; others you need to keep in mind when you read the results.

**What our scripts handle**

- **Speed and memory.** Earlier versions of misnomer loaded their two models again for
  every text and ran out of memory on pages of several thousand words, even on an 80 GB
  GPU. Both are fixed in misnomer (`misnomer.Scorer` loads the models once), and
  `semantic_errors.py` uses it: 60 pages take 2 to 15 minutes, and our Arabic pages, which
  could not be scored before, now can.
- **Long pages.** misnomer's word alignment still slows down with the square of the page
  length. `semantic_errors.py` cuts pages of more than 120 words into pieces of about 60 at
  words where the answer and the reference agree, and scores each piece.
- **Loops and short answers.** Aligned against a whole page, a loop or an answer that
  stopped after the first line produces hundreds of meaningless substitutions. misnomer
  does not report coverage. `semantic_errors.py` skips answers more than twice the length
  of the reference, and `error_kinds.py` counts answers with less than half the
  reference's words as omissions and leaves both out of the per-word rates.
- **Errors in the reference.** misnomer compares one answer with one reference, so a
  mistake in the reference counts against the model. `error_kinds.py` sets aside a
  substitution that at least half the models make on the same word, as the article does.
  This needs four or more prediction files for the same test set. On the newspaper
  regions it set aside 726 pairs, most of them OCR errors in the transcription.
- **CHURRO-3B's answers** are XML. Both scripts convert them to plain text first.

**What to keep in mind**

- **Pages give noisier evidence than lines and regions.** When a model reads columns or
  marginal notes in a different order from the reference, words are paired with
  unrelated words. Substitutions whose alignment misnomer itself rates as weak (anchor
  confidence below 0.25) are left out of *more expected*, but they are still in the
  per-1,000-word counts.
- **Declare the spelling conventions of your transcriptions.** By default, misnomer
  applies no historical conventions, so a model that modernizes old letter forms
  (*uictorieuses* → *victorieuses*, *soıt* → *soit*) is charged with a substituted word.
  Choose a profile with `--tradition`: `early-modern-latin-print` (u/v, i/j, æ/œ),
  `early-modern-german-fraktur`, or `medieval-latin-script` (u/v, i/j, dotless ı, r
  rotunda, insular d, t, f and s). Under a profile, these changes are counted as
  modernized spellings instead. With the medieval profile, the +10,000-line model's
  invisible errors on medieval lines fell from 18 to 12.5 per 1,000 words.

  Spelling changes that are not letter forms, such as Dutch *duyzend* → *duizend* or Spanish
  *Deziembre* → *diciembre*, are still counted as substitutions under any profile. If your
  edition normalizes spelling, some invisible errors in your results are not errors for
  you. Read the examples in `substitutions_all` in the `.misnomer.json` file before you
  trust a count.
- **Garble is overcounted for historical languages.** The garble check looks words up in a
  modern dictionary (pyspellchecker), so a correct early modern word is treated as not a
  word. On Spanish handwriting and medieval French it reported more than 200 garbled words
  per 1,000, including many correct ones. Compare garble between models on the same test
  set; don't read it as an absolute rate.
- **Abbreviations are counted as errors.** An expanded abbreviation (*ꝑ* → *per*) is
  counted as a substitution against a reference that keeps it. If your conventions expand
  abbreviations, train and test on references that do the same (see [transcription
  conventions](conventions.md)).
- **Names are found by capital letters.** A capitalized word that is not the first in its
  text counts as a name. This overcounts German, where every noun is capitalized, and
  all-caps headings, and it finds no names in scripts without capital letters.
- **Case and punctuation can count as a substitution.** *a.m* for *AM* is labelled as a
  meaning-level substitution. These are rare, but check the examples.
- **The judge is a small model of modern language** (Qwen2.5-0.5B). It knows modern spelling
  and common names. For Middle French or early modern Spanish its preferences are rough,
  so read *more expected* as a tendency, not an exact figure.
- **Some material could not be scored.** For Aljamiado (Spanish in Arabic script), the
  dictionary and the language model have nothing to go on. For Arabic, names cannot be
  found by capital letters, and the small judge knows Arabic less well than European
  languages, so read *more expected* there with care.
- **Small samples:** 31 to 100 pages, or 200 to 300 lines, per dataset. Differences of a
  few per 1,000 words, or a few percentage points, are within the noise.

## What to take away

- Fine-tuning on your own transcriptions reduces invisible errors and invented text, but
  the errors that remain are as fluent as before. Proofread names, places, numbers and
  anything you will quote.
- Declare the spelling conventions you transcribe with, and count modernized spellings
  separately from other errors.
- Count omissions separately: the number of pages where the answer is much shorter than
  expected, and the share of words missing. Check `max_new_tokens` against your longest
  page.
- A model that scores well on the text it returns may be returning less. Compare coverage
  before you choose a model for a whole collection.
- Next: [how much data you need](how-much-data.md), [choosing a
  model](choosing-a-model.md) and [transcription conventions](conventions.md).
