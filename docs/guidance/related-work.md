---
use_cases: [N4, N5, N6]
---

# What the field has found

The guidance on this site comes from our own experiments: a few dozen fine-tunes on
Della, on a dozen kinds of material. How far do they agree with what others have found?
This page sets each of our main findings beside published studies of handwritten and
printed text recognition (HTR and OCR). For each finding it says whether other work
**confirms** it, **qualifies** it (agrees only in part or only under some conditions),
**contradicts** it, or has **not studied** it. Where nobody has run a comparable test, our
result **extends** what is known, and you should treat it with the caution owed to a
single set of experiments.

This site is the only publication of these experiments so far. Where a finding below
rests on our analysis alone, such as comparing CHURRO-3B with its base model, we say so.

**In short:**

- **Most of our findings agree with the literature.** The field agrees that print needs
  less training data than handwriting, that a few pages of one manuscript go a long way,
  and that unseen hands stay harder. It also agrees that VLMs make fluent, plausible
  errors, that reference transcriptions contain mistakes, and that dense pages must be
  cut into regions.
- **A compact, conventional recognizer is a serious alternative.** On the same 423 Old
  Norse lines, a kraken model trained on a laptop matched our fine-tuned Qwen3-VL-8B
  ([Kapitan & Vidal-Gorène 2025](#ref-kapitan2025)). Compact recognizers also beat a 9B
  VLM on most medieval test sets and ran about 45 times faster
  ([Kiessling 2027](#ref-kiessling2027)). Try one before you fine-tune a VLM.
- **Model generation matters more than model size.** Studies from 2024–25 often found
  that Transkribus beat LLMs on historical handwriting; studies of 2025–26 models mostly
  find the reverse. Check how old the models in any comparison are, including ours.
- **Several of our results have no published counterpart.** These are training on lines
  vs whole pages, which part of a VLM to train, the effect of fine-tuning on plausible
  and name errors, and how much of the page CHURRO-3B leaves out. Where the evidence is
  close, it mostly agrees with us; one Arabic study disagrees on which part to train.
- **The field has no shared way to classify errors.** Everyone who looks beyond the
  character error rate (CER) finds it hides what matters, but each study classifies
  errors differently. That includes ours, which uses
  [misnomer](kinds-of-errors.md).

## How we searched

We listed 22 findings from our guidance and case studies and searched for comparable
studies in five groups: data size, model choice, fine-tuning and transfer, errors and
evaluation, and layout and rights. We searched OpenAlex, arXiv, HAL, the ACL Anthology
and the web, and read the full text where we could. A second pass then checked each source
against what it actually says: 95 sources in all, of which 61 were confirmed as
summarized and 34 needed a correction to a number, a venue or how far they support us.
The corrections are applied below. We include peer-reviewed papers, preprints and a
few practitioner sources (vendor documentation, a historian's blog), and say which is
which.

Three things make comparisons rough:

- **Different measures.** Some studies report character accuracy rather than CER (CER is
  roughly 1 minus accuracy), some normalized Levenshtein similarity (higher is better),
  some normalize case and punctuation before scoring. We compare like with like where we
  can and say so where we cannot.
- **Different model generations.** Most published comparisons use models a generation or
  two older than ours.
- **Overlapping data.** Our CHURRO-DS test sets come from the same collections as
  CHURRO-3B's training data, as do the CHURRO paper's own.

## Summary

| Our finding | What others found | Verdict |
|---|---|---|
| 1. Print needs 50–250 pages; handwriting keeps improving ([how much data](how-much-data.md)) | Same shape for conventional recognizers; no VLM learning curve published | Consistent; **not studied for VLMs** |
| 2. Train on lines, not whole pages, if you have lines | No controlled comparison; indirect evidence agrees | **Not studied** |
| 3. 8 pages of Old Norse beat every frontier model ([Old Norse](../case-studies/old-norse.md)) | A kraken model on the same lines did as well | **Qualified** |
| 4. Untrained models modernize; fine-tuning keeps diplomatic spelling ([Icelandic print](../case-studies/icelandic-print.md), [conventions](conventions.md)) | Modernizing confirmed; fine-tuning reduces it but does not remove it | **Confirmed, qualified** |
| 5. Bigger open models barely helped ([choosing a model](choosing-a-model.md)) | Scale is not reliably better for OCR, but sometimes helps on handwriting | **Qualified** |
| 6. CHURRO-3B beat every general open model | True on its own domain; specialists collapse outside it | **Qualified** |
| 7. Frontier models read ordinary handwriting best; fine-tuning wins for unusual scripts | Agrees for recent models; older studies found the opposite | **Qualified** |
| 8. A compact OCR model (PaddleOCR-VL) is a strong first try | Agrees, but which compact model wins depends on script | **Qualified** |
| 9. Training the vision tower matters most ([vision or language](../case-studies/vision-or-language.md)) | No direct ablation; one Arabic study contradicts | **Extends** (one contrary result) |
| 10. A model trained on one archive reads a sibling archive worse ([Dutch archives](../case-studies/dutch-archives.md)) | Forgetting is documented; one VLM study is mixed | **Confirmed** |
| 11. Unseen manuscripts stay harder | Same ratio on CATMuS | **Confirmed** |
| 12. Open training data covers ~13 mostly European languages ([languages](languages.md)) | Agrees; no one has counted before | **Confirmed** |
| 13. Fine-tuning cuts plausible-word errors, not their fluency ([kinds of errors](kinds-of-errors.md)) | Mechanism confirmed; no before/after study | **Extends** |
| 14. Fine-tuned models still swap names, less often | Name swaps documented for untrained VLMs only | **Extends** |
| 15. Fine-tuning removes most loops and invented text | Agrees, but a tail of severe errors can remain | **Qualified** |
| 16. Whether fine-tuning keeps old spellings depends on the material | Silent normalization confirmed, in both directions | **Qualified** |
| 17. Reference transcriptions contain errors | Widely documented | **Confirmed** |
| 18. CER alone hides the kinds of error | Broad consensus | **Confirmed** |
| 19. Whole dense pages fail; regions work ([newspapers](../case-studies/newspapers.md)) | Agrees for newspapers; less so for simpler pages | **Confirmed** |
| 20. VLMs leave text out; measure coverage | Agrees; CHURRO-3B's omissions not reported elsewhere | **Confirmed** |
| 21. Reading order inflates whole-page CER | Well established | **Confirmed** |
| 22. Keep restricted scans local; check terms of reuse ([rights](rights.md)) | Principles agree; no empirical study | **Confirmed** (in principle) |

## How much data

### Print and handwriting (finding 1)

Our learning curves show printed pages reaching a low error rate with 50–250 pages and
then flattening, while handwriting keeps improving. Studies of conventional (non-VLM)
recognizers show the same split. On Fraktur newspaper pages, Transkribus HTR+ reached CER
0.56% with 50 pages and 0.48% with 150, with no significant gain beyond 50
([Ströbel et al. 2020](#ref-strobel2020)). Their newspaper pages are dense, so 50 of them
hold far more lines than 50 book pages. For handwriting, error keeps falling as pages are
added: from 24% with no pages of the target document to 13% with one, 8.9% with four and
5.6% with sixteen ([Barrere et al. 2024](#ref-barrere2024)). On 15th-century German letter
books it was still falling at 8,000 lines, about 270 pages
([Mayr et al. 2025](#ref-mayr2025)). Transkribus's own guidance says the same in words:
about 5,000 words for print and at least 10,000 words per hand
([Transkribus help](#ref-transkribus-help)).

Nobody has published a learning curve for fine-tuning a VLM on historical pages, so ours
appears to be the first. Two differences matter. The conventional studies adapt to a
single document, while our Spanish handwriting curve mixes many collections, which is
probably why it is still at 24% after 1,000 pages. And CHURRO-3B's 12-point gap between
print and handwriting ([Semnani et al. 2025](#ref-semnani2025)) compares test sets with
different language mixes, so it does not isolate the effect of script.

### Lines or whole pages (finding 2)

We found no study that trains the same model on lines and on whole pages from the same
collection with the same budget; our own comparison is confounded too, because it uses
different collections. The indirect evidence fits. Nearly every data-size study above
trains line recognizers. One edition project aligned its text to lines rather than train
on pages ([Kovács & Luger 2026](#ref-kovacs2026)). And the DAN page-level recognizer, trained on
real pages without synthetic pretraining data, failed (CER 81%) because it "learned the
language from the training set" rather than the image
([Coquenet et al. 2023](#ref-coquenet2023)). That is the same failure as our whole-page
models writing plausible text. A controlled test, for example on CREMMA or CATMuS lines
against the same pages, would fill a real gap.

### A few pages of one manuscript (finding 3)

Two studies used exactly our data, and both temper the finding.

- **Old Norse.** [Kapitan & Vidal-Gorène (2025)](#ref-kapitan2025) fine-tuned the kraken
  CATMuS model on the same 423 lines and tested on the same split. They reached about
  0.12 CER on the trained-on manuscripts and 0.22 on unseen ones, on a laptop without a
  GPU. Our Qwen3-VL-8B reached 0.15 / 0.24 at 3 epochs and 0.09 / 0.20 at 10. So it is
  true that 8 pages beat every frontier model, but a small conventional model does it too.
  (They report character accuracy, so their CER is approximate.)
- **Aljamiado.** [Brisville-Fertin (2026)](#ref-brisville2026) trained kraken on about
  8,600 lines of the same IRHAS data and reached CER about 0.073 on our test fold. Our
  Qwen with 8,000 lines reached 0.054. Untrained Arabic-script models scored 0.58–0.63,
  like our untrained Qwen (0.64). 57% of the kraken model's remaining errors were vowel
  marks, which agrees with our analysis scored with and without them. His line masks were
  corrected by hand, which helps a line model.

Small training sets help in every study we found: 4 pages per manuscript raised accuracy
by 3 to 35 points on medieval French ([Pinche 2023](#ref-pinche2023)), and 16 lines cut
errors by a quarter on average for a writer ([Kohút & Hradiš 2023](#ref-kohut2023)). The
differences are in how few lines are enough. Kraken's recognizer improved with 20 lines;
the compact PP-OCRv6 model got worse at 20 and improved from 40–80 lines on most
manuscripts ([Kiessling 2027](#ref-kiessling2027)). Models that generate text one token
at a time, as VLMs do, seem to need more: Kohút & Hradiš note, as a preliminary result,
that such models overfit a few adaptation lines, and a sequence-to-sequence recognizer
collapsed below 4,000 lines ([Mayr et al. 2025](#ref-mayr2025)). That fits our finding that
100 lines left Qwen worse than untrained.

### Spelling and conventions (finding 4)

That VLMs pull toward the modern or more probable form is documented. On modern English
handwriting, 41–54% of VLMs' wrong real words were ones a language model found more
probable, against 6–8% for conventional engines
([Haverals & Janco 2027](#ref-haverals2027)). A Qwen2.5-VL-7B fine-tuned on about 195,000
lines of 18th-century print that kept long s still wrote *Ancient* for *Antient* and
*employ* for *imploy* ([Vesalainen et al. 2026](#ref-vesalainen2026)). So fine-tuning
reduces modernization but does not remove it, which fits the 2% of period letters our
Icelandic model still got wrong.

That conventions decide what a model learns and how much data it needs is also supported.
Expanding abbreviations needed far more data than keeping them, at least for one kind of
recognizer ([Mayr et al. 2025](#ref-mayr2025)); harmonizing characters improved accuracy
by a point ([Pinche 2023](#ref-pinche2023)); merging two letter forms into one class
confused the Old Norse model ([Kapitan & Vidal-Gorène 2025](#ref-kapitan2025)).

One study qualifies our advice that a model cannot reliably learn a mix of conventions.
MEDUSA, a VLM trained on lines in mixed conventions with each source's convention named in
the prompt, produced either convention on request, with the same error rate
([Moins et al. 2026](#ref-moins2026)). It was tested only on 8 Old French pages, which the
authors call a favourable case. If you combine datasets with different conventions,
naming the convention in the prompt is worth trying.

## Choosing a model

### Bigger open models (finding 5)

Several studies find that size within one model family does not reliably help OCR.
Qwen2.5-VL-3B beat the 72B model on CHURRO-DS print
([Semnani et al. 2025](#ref-semnani2025)); the 7B beat the 72B on ancient Chinese pages
([Yu et al. 2026](#ref-yu2026)); GPT-4o-mini beat GPT-4o on the Bentham papers
([Crosilla et al. 2025](#ref-crosilla2025)). But the 72B beat the 3B by 12 points on
CHURRO-DS handwriting, and Qwen3-VL-8B beat the 2B on Greek and Arabic
([Karamolegkou et al. 2026](#ref-karamolegkou2026)). Qwen3.8-27B was close to the best
frontier models on historical print (CER 0.068 vs 0.035–0.046)
([Götz 2026](#ref-gotz2026)), though that study had no 8B model to compare. Above about
8B, more parameters sometimes help on handwriting and rarely on print. No one has
compared the sizes we did, or reported time per page against accuracy.

### Specialist models (finding 6)

The CHURRO paper reports the same result as ours on its own test set: CHURRO-3B beat every
untrained open model up to 72B ([Semnani et al. 2025](#ref-semnani2025)). Specialists win
on what they were trained on and collapse outside it. An Arabic OCR model scored CER 1.67
(more errors than characters) on manuscript lines ([Farazi et al. 2026](#ref-farazi2026));
another Arabic specialist led its own benchmark ([Heakl et al. 2025](#ref-heakl2025)) but
scored CER 1.11 on Arabic pages from another source ([Hennara et al. 2025](#ref-hennara2025)); MEDUSA lost to a compact model on Latin and
Spanish ([Kiessling 2027](#ref-kiessling2027)). Our own comparison of CHURRO-3B with its
base model is the only test of CHURRO-3B we know of outside its authors'.

### Frontier models and fine-tuning (finding 7)

For ordinary handwriting, recent studies agree with us that frontier models do best
untrained. On unpublished 18th–19th-century English pages, Claude Sonnet 3.5 (strict CER
7.3%) edged out Transkribus Titan (8.0%), while Gemini (8.5%) and GPT-4o (11.0%) did not
([Humphries et al. 2025](#ref-humphries2025)). On the same pages Gemini 3 Pro later
reached 1.67% ([Humphries 2025, blog](#ref-humphries-blog)). On historical print, frontier
models led clearly ([Greif et al. 2025](#ref-greif2025); [Götz 2026](#ref-gotz2026)).

Older studies found the reverse. Transkribus Titan beat 2024–25 LLMs on German historical
handwriting (READ 2016: 40.6% vs 71.2%) and narrowly on Bentham
([Crosilla et al. 2025](#ref-crosilla2025)), and a vendor comparison found the same
([Transkribus 2025](#ref-transkribus2025)). We read the change as a matter of model
generation, but that is our inference: no study tests it.

On the other side of our finding, fine-tuned open VLMs made Manchu readable
([Chung & Choi 2026](#ref-chung2026)), and refusals are widely reported (Gemini's
"recitation" stops, GPT-4o refusals, near-empty Claude Haiku answers). We found no
frontier-model evaluation of Syriac or of Old Norse diplomatic transcription, no report of
the Syriac refusals we saw, and no controlled test of giving frontier models example lines
in the prompt.

### Compact OCR models (finding 8)

Compact OCR-specific models often match much larger general VLMs, but which one wins
depends on the script. LightOnOCR-1B tied the best system on Ancient Greek but trailed
Qwen3-VL-8B on Arabic books, where a kraken line model trained on Arabic print (CER 3.1)
beat every VLM ([Karamolegkou et al. 2026](#ref-karamolegkou2026)). PaddleOCR-VL's
vendor reports it beating Qwen2.5-VL-72B on Arabic lines, on an in-house set
([Cui et al. 2025](#ref-cui2025)). We found no independent test of PaddleOCR-VL on
historical Arabic print besides ours.

The strongest compact alternatives are not VLMs at all. Kiessling's fine-tuned PP-OCRv6
beat the 9B MEDUSA on medieval French (CER 3.36 vs 3.74), Latin (8.70 vs 13.07) and
Spanish (7.99 vs 11.19) and ran about 45 times faster
([Kiessling 2027](#ref-kiessling2027)), though he could not reproduce MEDUSA's published
scores. For a script with a good line model (Arabic print, medieval Latin script) and
existing line segmentation, a conventional recognizer such as kraken is a fair baseline to
run before fine-tuning a VLM. VLMs earn their cost when you need whole pages without
segmentation, or a script no line model covers.

**Our own test.** We trained kraken 7's default recognizer and PP-OCRv6 (small) from
scratch on exactly the line crops and texts our VLM adapters were trained on, and scored them
the same way (character error rate over all test lines; median line in brackets):

| Lines | kraken default | PP-OCRv6 small | best fine-tuned VLM |
|---|---|---|---|
| Medieval French (CREMMA), 9,500 training lines, 836 test | 0.070 (0.056) | 0.074 (0.056) | 0.060 (0.035), Qwen3-VL-8B |
| Old Norse (Bifrost, OICEN), 6,242 training lines, 449 test | – | 0.121 (0.082) | 0.096 (0.079), Qwen3-VL-8B |

The VLMs were ahead, by about a fifth on medieval French and on Old Norse overall, though on a
typical Old Norse line the two were nearly level. PP-OCRv6 trained in 38 minutes (French) and
about 2 hours (Old Norse) on one GPU, and read 21–29 lines a second one at a time, against
1–4.5 for the VLMs in batches. Unlike Kiessling, we did not start from a pretrained recognizer,
which should narrow the gap. kraken's default recognizer could not finish on Old Norse: it
reads each line at full resolution, and these crops are about 5,000 px wide (epochs took over
1.5 hours).

## Fine-tuning and transfer

### Which part of the model to train (finding 9)

We found no published comparison of training the vision tower alone, the language model
alone, or both, for historical handwriting, so our result extends the field. The close
evidence is mixed:

- **For:** an encoder that has not been trained on handwriting leaves information the
  decoder "cannot recover", and unfreezing it lowered CER by about 1 point
  ([Garrido-Munoz & Calvo-Zaragoza 2026](#ref-garrido2026)). Training the backbones with
  LoRA beat freezing them by about 9 points in a general VLM study
  ([Laurençon et al. 2024](#ref-laurencon2024)).
- **Against:** for modern Arabic print on Qwen2.5-VL-3B, training only the decoder with
  the vision encoder frozen beat both full fine-tuning and LoRA (ChrF 89.8 vs 84.8 and
  85.5) ([Hennara et al. 2025](#ref-hennara2025)). On general visual question answering,
  unfreezing the encoder gave little or nothing ([Zhou et al. 2024](#ref-zhou2024)).

The two sides fit one reading: the vision tower matters most when the script looks new to
the model, and less when the model can already read it, as with modern Arabic print.
Our test languages (Old Norse, Syriac) were visually unfamiliar. If your script is one the
model already reads well, training only the language model is worth a comparison.

### Reusing a model on another archive (finding 10)

Forgetting is documented. Compact recognizers did best on Czech before any fine-tuning and
tended to get worse as more CATMuS data was added ([Kiessling 2027](#ref-kiessling2027)).
An Ottoman Turkish Qwen2.5-VL-3B fine-tuned with LoRA on vision and language, as ours was,
cut CER on its own script style from 0.68 to 0.21. On an unseen style its CER improved
slightly while word error and chrF++ got worse, and the ranking of models on their own
material did not predict their ranking on other material
([Usta et al. 2026](#ref-usta2026)). Adding related data helps, as we found: related
medieval corpora cut CER on an unseen cartulary from 0.30 to 0.16, and 10 pages of the
cartulary itself brought it to 0.095 ([Torres Aguilar & Jolivet 2023](#ref-torres2023)).
No study tests a VLM on a sibling archive of the same language and period, as our States
General and Koloniën test does.

### Unseen hands (finding 11)

On CATMuS medieval manuscripts, CER was 2.5–2.8 times higher on manuscripts not in
training (kraken 4.7% vs 13.1%) ([Clérice et al. 2024](#ref-clerice2024)). Our Old Norse
runs were 1.6–2.2 times higher in comparable runs, and Kapitan & Vidal-Gorène's about 1.8.
The gap shrinks with large, varied training data in a regular script: a model trained on
many Kurrent hands reached 3.4% CER on similar unseen hands
([Hodel et al. 2021](#ref-hodel2021)), and regular bookhands generalized well where
cursive did not ([Torres Aguilar & Jolivet 2023](#ref-torres2023)).

### Training data by language (finding 12)

CHURRO-DS "still underrepresents some languages": only 29 of its 46 language clusters had
enough pages for a test set ([Semnani et al. 2025](#ref-semnani2025)). CATMuS covers ten
languages in Latin script, some with one or two manuscripts
([Clérice et al. 2024](#ref-clerice2024)). The strongest support for transcribing your own
pages comes from the 2026 medieval handwriting competition: on Czech, only teams that added
Czech data beat the baseline by much ([Kiessling et al. 2026](#ref-kiessling2026icdar)).
We found no published count of open HTR data by language, so our tally from
`find_data.py` appears to be the first.

## Errors and evaluation

### Plausible-word errors (finding 13)

That language-model priors produce plausible wrong words is well established
([Haverals & Janco 2027](#ref-haverals2027); [Karamolegkou et al. 2026](#ref-karamolegkou2026)),
and a fine-tuned Qwen2.5-VL still made fluent substitutions at 0.6% CER
([Vesalainen et al. 2026](#ref-vesalainen2026)). No study measures plausible-word errors
before and after fine-tuning, so our results are new: such errors fell roughly in step
with other errors, and the share pointing toward the more probable word stayed at
65–77%. That share is not directly comparable with Haverals & Janco's 41–54%, which comes
from modern English handwriting and a different auditing model.

### Names (finding 14)

Untrained VLMs swap one name for another of the same kind, and add names to lists, even
where the image is legible ([Gardella et al. 2026](#ref-gardella2026)). Names had a higher
error rate than other text for all 18 systems in one entity-aware evaluation, although its
authors warn that their entity measure is sensitive to layout
([Mariño et al. 2026](#ref-marino2026)). No study measures name errors after
fine-tuning, so our finding (fewer, but still there) is new. Older studies of the effect
of OCR errors on named-entity recognition ([van Strien et al. 2020](#ref-vanstrien2020);
[Hamdi et al. 2022](#ref-hamdi2022)) used garbled text, not fluent swaps.

### Loops and invented text (finding 15)

Repetition loops and text with no basis in the image are failures of VLMs, not of
conventional recognizers ([Karamolegkou et al. 2026](#ref-karamolegkou2026);
[Gardella et al. 2026](#ref-gardella2026)). The one before/after study qualifies our
finding: LoRA fine-tuning of Qwen3-VL-8B on Greek print halved mean CER, but the mean
stayed about 2.6 times the median. More data did "comparatively little" to reduce severe
errors; filtering noisy training labels did ([Karamolegkou et al., ACDC 2026](#ref-karamolegkou2026acdc)).
Fine-tuning removes most gross failures, but a tail can remain, and clean labels matter.

### Spelling normalization (finding 16)

Silent normalization changes scores: modernizing long s and *w* alone would have cut
GPT-4o's gain from post-correcting English OCR from 58% to 35%
([Kanerva et al. 2025](#ref-kanerva2025)). It runs in both directions. On 18th-century
Russian print, models both modernized letters and inserted archaic ones that were not on
the page ([Levchenko 2025](#ref-levchenko2025)). No study compares fine-tuned and frontier
models on how often they normalize, or tracks it along a learning curve, as our Spanish
and medieval French results do.

### Errors in the reference (finding 17)

References contain errors, and they inflate measured error. Correcting 1,900 suspicious
Bullinger test lines cut CER on those lines from 19.5% to 12.9% for one model
([Jungo et al. 2023](#ref-jungo2023)). Haverals & Janco set aside IAM pairs where most
systems agreed against the reference, the same rule we use. No source checks our 2.8%
figure for the French newspaper reference; we found no audit of that dataset.

### Beyond CER (finding 18)

This is a broad consensus. Models with similar accuracy "differ substantially in error
locality, detectability, and downstream scholarly risk"
([Vesalainen et al. 2026](#ref-vesalainen2026)); one paper is titled "When Low CER is Not
Enough" ([Gardella et al. 2026](#ref-gardella2026)); older work showed CER depends on the
tool and on reading order ([Neudecker et al. 2021](#ref-neudecker2021);
[Clausner et al. 2020](#ref-clausner2020)). But there is no agreed taxonomy: misnomer,
Karamolegkou et al.'s eight categories, Vesalainen et al.'s hypotheses and Boroş et al.'s
classes do not line up. Report CER, and say which error typing you used.

## Layout and coverage

### Whole pages and regions (finding 19)

For newspapers, the evidence agrees. In OmniDocBench, general VLMs had edit distances of
0.68–0.90 on newspaper pages against 0.17–0.19 for layout-based pipelines, which the authors
blame on resolution and output length ([Ouyang et al. 2025](#ref-ouyang2025)). A pipeline
for Boston Public Library newspapers read 83 million crops rather than whole scans
([Cargnelutti et al. 2026](#ref-cargnelutti2026)). On 19th-century serials, Pixtral 12B's mean CER was 0.27 while its median was 0.01,
because some answers looped up to the token limit; that study varied how regions were
cropped rather than comparing whole pages ([Bourne 2025](#ref-bourne2025)). This evidence is
less independent than it looks (modern PDFs, older VLMs, and the Boston observation is
unquantified), and less dense material reads fine whole: Gemini reached 1.27% CER on city
directories ([Greif et al. 2025](#ref-greif2025)). Segmentation helps only if the boxes
are good: CHURRO's combination of a layout service with Gemini did worse than either
alone ([Semnani et al. 2025](#ref-semnani2025)). No study compares one VLM reading the
same newspaper pages whole and by region, or fine-tuned on regions, as we did.

### Coverage (finding 20)

Omission is a documented VLM failure. OmniDocBench names "missing content in dense pages"
as a main cause of errors ([Ouyang et al. 2025](#ref-ouyang2025)). A 512-token output cap
raised Qwen2.5-VL's CER on rendered Arabic text from 3.8% to 36.3%; the authors flag answers
shorter than half the reference, our threshold too, and recommend reporting the ratio of
prediction length to reference length ([Farazi et al. 2026](#ref-farazi2026)). In an audit
of a French benchmark, missing paragraphs were the most common real model error
([Rigal et al. 2026](#ref-rigal2026)). The CHURRO paper reports one degeneration loop but
does not measure CHURRO-3B's coverage, so our finding that it returned less than half the
page on a third of pages has no published counterpart.

### Reading order (finding 21)

On page-level HTR, the gap between word error rate and an order-free word error rate
tracks reading-order mismatch: 72% against 27% on double pages
([Vidal et al. 2023](#ref-vidal2023)). Our order-free word error does the same job;
Vidal et al.'s bWER is the standard version and worth reporting beside it. Tools exist that
separate misplaced lines from misread ones ([Hermes et al. 2026](#ref-hermes2026)).

### Rights and privacy (finding 22)

Practitioners agree that image rights can block training even when transcriptions are free
to share, and that personal data in archives calls for anonymization and data
minimization ([Romein et al. 2024](#ref-romein2024); [Maness & Pham 2022](#ref-maness2022);
[Lee 2023](#ref-lee2023)). Some archives refuse to let AI companies train on their
holdings ([Rockefeller Archive Center](#ref-rac)). We found no study of the risks of
sending archival images to commercial APIs, or of whether a fine-tuned adapter memorizes
its training text. Our advice to keep restricted scans local follows from principle, not
from measurement.

## From practice: Daniel van Strien's posts

Practitioner write-ups, not peer-reviewed, but with numbers and code, and close to what
library and archive projects do. The ones that bear on this guide:

- **Loops** ([December 2026](https://danielvanstrien.xyz/posts/2026/ocr-loop-checks/)): 19 of
  26 OCR models looped on at least one of 2,165 pages. Compressing the last 500 characters
  caught 736 of 749 looped pages, with 51 false flags in about 40,000 (thresholds tuned on the
  same data). `predict.py` uses this check. See [finding 15](#loops-and-invented-text-finding-15).
- **Cost** ([November 2026](https://danielvanstrien.xyz/posts/2026/ocr-cost-trend/)): open OCR
  became about five times cheaper in 18 months ($0.095 per 1,000 pages with LightOnOCR-3-0.8B),
  and running a model better saved more than switching models. Blank pages draw invented text
  from several models.
- **Reading benchmarks** ([July 2026](https://danielvanstrien.xyz/posts/2026/ocr-old-scans/)):
  on old scans, the headline score and the score for transcribing the text rank models
  differently, because some checks reward leaving text out.
- **Re-OCR** ([February 2026](https://danielvanstrien.xyz/posts/2026/re-ocr-collections/)):
  about $0.002 a page; test 2–3 models on 20–50 pages first; staff time is the real cost.
- **Structured extraction** ([June 2026](https://danielvanstrien.xyz/posts/2026/nuextract-index-cards/)):
  a 4B extraction model fine-tuned with LoRA on about 430 index cards rose from field F1 0.24
  to 0.89. See [Beyond plain text](beyond-plain-text.md).
- **Evaluation splits** ([May 2026](https://danielvanstrien.xyz/posts/2026/agent-race-traces/)):
  a 22-point F1 gap between random and source-stratified splits for the same model.
- **Patterns** ([*AI Patterns for GLAM*](https://danielvanstrien.xyz/ai-patterns-for-glam/)):
  start with an off-the-shelf model and fine-tune only when evaluation shows the need;
  when extending a community model, keep some of its original training examples in the mix.

## What is still open

Experiments that would fill gaps the literature leaves, and that this project could run:

1. **Lines vs pages** on the same collection with the same transcription budget.
2. **A kraken or PP-OCRv6 baseline** next to every VLM result where line segmentation
   exists: done for medieval French and Old Norse lines (above); Aljamiado and Arabic print
   remain, as does starting from a pretrained recognizer.
3. **Which part to train** on a script the model already reads well, to test the
   contrary Arabic result.
4. **Plausible-word and name errors along a learning curve**, with a second auditing model
   to check that the measure does not depend on misnomer's.
5. **Sibling-archive transfer with remedies**: mixing in old data while training, or merging
   adapters.

## References

<span id="ref-barrere2024"></span>Barrere, K., Soullard, Y., Lemaître, A., & Coüasnon, B. (2024). Training transformer architectures on few annotated data: an application to historical handwritten text recognition. *IJDAR* 27(4), 553–566. <https://doi.org/10.1007/s10032-023-00459-2>

<span id="ref-bourne2025"></span>Bourne, J. (2025). Reading the unreadable: creating a dataset of 19th century English newspapers using image-to-text language models. *Digital Scholarship in the Humanities*. <https://doi.org/10.1093/llc/fqaf151>

<span id="ref-brisville2026"></span>Brisville-Fertin, O. (2026). Ibero-Romance Handwriting in Arabic Script (IRHAS): a first step to manuscript text recognition in Spanish Ajami (Aljamiado). *Journal of Open Humanities Data* 12. <https://doi.org/10.5334/johd.646>

<span id="ref-cargnelutti2026"></span>Cargnelutti, M., et al. (2026). Institutional Newspapers Pipeline: deriving billions of high quality tokens from historical newspapers. arXiv preprint. <https://doi.org/10.48550/arxiv.2608.18972>

<span id="ref-chung2026"></span>Chung, Y. H. M., & Choi, D. (2026). Fine-tuning vision–language models as OCR systems for low-resource languages: a case study of Manchu. *Computational Humanities Research*. <https://doi.org/10.1017/chr.2026.10042>

<span id="ref-clausner2020"></span>Clausner, C., et al. (2020). Flexible character accuracy measure for reading-order-independent evaluation. *Pattern Recognition Letters*. <https://doi.org/10.1016/j.patrec.2020.02.003>

<span id="ref-clerice2024"></span>Clérice, T., et al. (2024). CATMuS Medieval: a multilingual large-scale cross-century dataset in Latin script for handwritten text recognition and beyond. *ICDAR 2024*, LNCS. <https://doi.org/10.1007/978-3-031-70543-4_11>

<span id="ref-coquenet2023"></span>Coquenet, D., Chatelain, C., & Paquet, T. (2023). DAN: a segmentation-free document attention network for handwritten document recognition. *IEEE TPAMI* 45(7). <https://doi.org/10.1109/tpami.2023.3235826>

<span id="ref-crosilla2025"></span>Crosilla, G., et al. (2025). Benchmarking large language models for handwritten text recognition. *Journal of Documentation* 81(7). <https://doi.org/10.1108/jd-03-2025-0082>

<span id="ref-cui2025"></span>Cui, C., et al. (2025). PaddleOCR-VL: boosting multilingual document parsing via a 0.9B ultra-compact vision-language model. Technical report, arXiv. <https://doi.org/10.48550/arxiv.2510.14528>

<span id="ref-farazi2026"></span>Farazi, M. R., et al. (2026). When do VLMs help Arabic manuscript OCR? A cross-dataset study. arXiv preprint. <https://doi.org/10.48550/arxiv.2608.22366>

<span id="ref-gardella2026"></span>Gardella, M., et al. (2026). When low CER is not enough: an analysis of hallucinations in vision-language OCR systems on historical Uruguayan documents. arXiv preprint. <https://doi.org/10.48550/arXiv.2607.24077>

<span id="ref-garrido2026"></span>Garrido-Munoz, C., & Calvo-Zaragoza, J. (2026). Handwritten text recognition lives in the high-pixel variance subspace. arXiv preprint. <https://doi.org/10.48550/arxiv.2609.35473>

<span id="ref-gotz2026"></span>Götz, P. (2026). Agents in the archive: does an agentic loop improve LLM transcription and extraction of historical print? arXiv preprint. <https://doi.org/10.48550/arxiv.2612.11774>

<span id="ref-greif2025"></span>Greif, G., et al. (2025). Multimodal LLMs for OCR, OCR post-correction, and named entity recognition in historical documents. arXiv preprint. <https://doi.org/10.48550/arxiv.2504.00414>

<span id="ref-hamdi2022"></span>Hamdi, A., et al. (2022). In-depth analysis of the impact of OCR errors on named entity recognition and linking. *Natural Language Engineering* 29(2). <https://doi.org/10.1017/S1351324922000110>

<span id="ref-haverals2027"></span>Haverals, W., & Janco, A. (2027). Not flawless, but good enough: vision-language models and the invisible errors of machine transcription. *Computational Humanities Research 2027*, Anthology of Computers and the Humanities 7, 339–355. <https://doi.org/10.63744/o8DwLMWnlzot>

<span id="ref-heakl2025"></span>Heakl, A., et al. (2025). KITAB-Bench: a comprehensive multi-domain benchmark for Arabic OCR and document understanding. *Findings of ACL 2025*. <https://doi.org/10.18653/v1/2025.findings-acl.1135>

<span id="ref-hennara2025"></span>Hennara, K., et al. (2025). Baseer: a vision-language model for Arabic document-to-Markdown OCR. arXiv preprint. <https://doi.org/10.48550/arxiv.2509.18174>

<span id="ref-hermes2026"></span>Hermes, J., et al. (2026). transcrEval: line-aware OCR evaluation for historical newspapers. Software and dataset, Zenodo. <https://doi.org/10.5281/zenodo.24564719>

<span id="ref-hodel2021"></span>Hodel, T., et al. (2021). General models for handwritten text recognition: feasibility and state-of-the art. German Kurrent as an example. *Journal of Open Humanities Data*. <https://doi.org/10.5334/johd.46>

<span id="ref-humphries2025"></span>Humphries, M., et al. (2025). Unlocking the archives: using large language models to transcribe handwritten historical documents. *Historical Methods*. <https://doi.org/10.1080/01615440.2025.2500309>

<span id="ref-humphries-blog"></span>Humphries, M. (2025, November 25). Gemini 3 solves handwriting recognition and it's a bitter lesson. *Generative History* (blog). <https://generativehistory.substack.com/p/gemini-3-solves-handwriting-recognition>

<span id="ref-jungo2023"></span>Jungo, M., et al. (2023). Impact of ground truth quality on handwriting recognition. *SOICT 2023*, ACM. <https://doi.org/10.1145/3628797.3628976>

<span id="ref-kanerva2025"></span>Kanerva, J., et al. (2025). OCR error post-correction with LLMs in historical documents: no free lunches. arXiv preprint. <https://doi.org/10.48550/arXiv.2502.01205>

<span id="ref-kapitan2025"></span>Kapitan, K. A., & Vidal-Gorène, C. (2025). Crossing the Bifrost: towards an open access FAIR HTR model for Old Norse manuscripts. *DH2025*, Lisbon. HAL hal-05088317. <https://enc.hal.science/hal-05088317v2>

<span id="ref-karamolegkou2026"></span>Karamolegkou, A., et al. (2026). Reading or guessing? Visual grounding failures of vision-language models for OCR in Ancient Greek and Arabic editions. arXiv preprint (v2). <https://doi.org/10.48550/arxiv.2605.27750>

<span id="ref-karamolegkou2026acdc"></span>Karamolegkou, A., et al. (2026). From editions to training data: distant supervision for Ancient Greek OCR and cross-architecture evaluation. HAL preprint hal-05732094. <https://hal.science/hal-05732094v1>

<span id="ref-kiessling2027"></span>Kiessling, B. (2027). A free lunch? Adapting PP-OCRv6 for historical text recognition. *Computational Humanities Research 2027*, Anthology of Computers and the Humanities 7, 306–318. <https://doi.org/10.63744/JVUIOjzAwtJw>

<span id="ref-kiessling2026icdar"></span>Kiessling, B., et al. (2026). ICDAR 2026 competition on multilingual medieval handwriting recognition. *ICDAR 2026*, LNCS. <https://doi.org/10.1007/978-3-032-36042-7_21>

<span id="ref-kohut2023"></span>Kohút, J., & Hradiš, M. (2023). Fine-tuning is a surprisingly effective domain adaptation baseline in handwriting recognition. *ICDAR 2023*, LNCS, 269–286. <https://doi.org/10.1007/978-3-031-41685-9_17>

<span id="ref-kovacs2026"></span>Kovács, T., & Luger, D. (2026). Reading the registers of Honorius III without manual line transcription: forced-aligned HTR, end to end, modular or hybrid. arXiv preprint. <https://doi.org/10.48550/arxiv.2610.35085>

<span id="ref-laurencon2024"></span>Laurençon, H., et al. (2024). What matters when building vision-language models? *NeurIPS 2024*. <https://doi.org/10.52202/079017-2789>

<span id="ref-lee2023"></span>Lee, B. C. G. (2023). The "Collections as ML Data" checklist for machine learning and cultural heritage. *JASIST*. <https://doi.org/10.1002/asi.24765>

<span id="ref-levchenko2025"></span>Levchenko, M. (2025). Evaluating LLMs for historical document OCR: a methodological framework for digital humanities. Workshop proceedings (RANLP 2025). <https://doi.org/10.26615/978-954-452-106-6-007>

<span id="ref-maness2022"></span>Maness, J. M., & Pham, K. (2022). Just because we can doesn't mean we should: on knowing and protecting data produced by the Jewish Consumptives' Relief Society. *Humanist Studies & the Digital Age*. <https://doi.org/10.5399/uo/hsda/7.1.8>

<span id="ref-marino2026"></span>Mariño, C., et al. (2026). Entity-aware evaluation of OCR systems for historical document transcription. arXiv preprint. <https://doi.org/10.48550/arXiv.2610.33004>

<span id="ref-mayr2025"></span>Mayr, M., et al. (2025). Data-efficient handwritten text recognition of diplomatic historical text. *Multimedia Tools and Applications* 84. <https://doi.org/10.1007/s11042-024-20545-9>

<span id="ref-moins2026"></span>Moins, T., et al. (2026). MEDUSA: a curriculum-based vision-language framework for multilingual medieval handwritten text recognition. *HIP'26* (8th International Workshop on Historical Document Imaging and Processing). HAL hal-05744493. <https://enc.hal.science/hal-05744493>

<span id="ref-neudecker2021"></span>Neudecker, C., et al. (2021). A survey of OCR evaluation tools and metrics. *HIP 2021*, ACM. <https://doi.org/10.1145/3476887.3476888>

<span id="ref-ouyang2025"></span>Ouyang, L., et al. (2025). OmniDocBench: benchmarking diverse PDF document parsing with comprehensive annotations. *CVPR 2025*. <https://doi.org/10.1109/cvpr52734.2025.02313>

<span id="ref-pinche2023"></span>Pinche, A. (2023). Generic HTR models for medieval manuscripts: the CREMMALab project. *Journal of Data Mining & Digital Humanities*. <https://doi.org/10.46298/jdmdh.10252>

<span id="ref-rac"></span>Rockefeller Archive Center (n.d.). AI use in our archival processes. Accessed 15 December 2026. <https://docs.rockarch.org/ai-archival-processes>

<span id="ref-rigal2026"></span>Rigal, B., et al. (2026). Benchmarking vision-language models for French PDF-to-Markdown conversion. arXiv preprint. <https://doi.org/10.48550/arxiv.2602.11960>

<span id="ref-romein2024"></span>Romein, C. A., et al. (2024). Exploring data provenance in handwritten text recognition infrastructure: sharing and reusing ground truth data, referencing models, and acknowledging contributions. *Journal of Data Mining & Digital Humanities*. <https://doi.org/10.46298/jdmdh.10403>

<span id="ref-semnani2025"></span>Semnani, S. J., Zhang, H., He, X., Tekgürler, M., & Lam, M. S. (2025). CHURRO: making history readable with an open-weight large vision-language model for high-accuracy, low-cost historical text recognition. *EMNLP 2025*. <https://doi.org/10.18653/v1/2025.emnlp-main.1763>

<span id="ref-strobel2020"></span>Ströbel, P., Clematide, S., & Volk, M. (2020). How much data do you need? About the creation of a ground truth for black letter and the effectiveness of neural OCR. *LREC 2020*, 3551–3559. <https://aclanthology.org/2020.lrec-1.436>

<span id="ref-torres2023"></span>Torres Aguilar, S., & Jolivet, V. (2023). Handwritten text recognition for documentary medieval manuscripts. *Journal of Data Mining and Digital Humanities*. <https://doi.org/10.46298/jdmdh.10484>

<span id="ref-transkribus-help"></span>Transkribus (n.d.). Data preparation. Transkribus Help Center. <https://help.transkribus.org/data-preparation>

<span id="ref-transkribus2025"></span>Transkribus (2025, June 20). New Text Titan I ter and how it compares to ChatGPT, Gemini and other LLMs. Vendor blog. <https://www.transkribus.org/blog/new-text-titan-i-ter-and-how-it-compares-to-chatgpt-gemini-and-other-llms>

<span id="ref-usta2026"></span>Usta, G., Alpoğlu, O., & Günaydın, F. (2026). Cross-lingual transfer learning and autonomous data bootstrapping for VLM-based Ottoman Turkish handwritten text recognition. Research Square preprint. <https://doi.org/10.21203/rs.3.rs-10418926/v1>

<span id="ref-vanstrien2020"></span>van Strien, D., et al. (2020). Assessing the impact of OCR quality on downstream NLP tasks. *ICAART 2020*. <https://doi.org/10.5220/0009169004840496>

<span id="ref-vesalainen2026"></span>Vesalainen, A., Mäkelä, E., Ruotsalainen, L., & Tolonen, M. (2026). Error patterns in historical OCR: a comparative analysis of TrOCR and Qwen2.5-VL. *ICDAR 2026*, LNCS, 247–264. <https://doi.org/10.1007/978-3-032-36042-7_15>

<span id="ref-vidal2023"></span>Vidal, E., et al. (2023). End-to-end page-level assessment of handwritten text recognition. *Pattern Recognition*. <https://doi.org/10.1016/j.patcog.2023.109695>

<span id="ref-yu2026"></span>Yu, H., et al. (2026). Benchmarking vision-language models on Chinese ancient documents: from OCR to knowledge reasoning. *Findings of ACL 2026*. <https://doi.org/10.18653/v1/2026.findings-acl.1438>

<span id="ref-zhou2024"></span>Zhou, X., et al. (2024). An empirical study on parameter-efficient fine-tuning for multimodal large language models. *Findings of ACL 2024*. <https://doi.org/10.18653/v1/2024.findings-acl.598>
