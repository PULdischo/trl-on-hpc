# Plan: beyond plain text — what fine-tuning changes

*Drafted 2026-12-15. Status: experiments 1 and 2 first; 3–5 to follow.*

## Question

VLMs can return more than plain text: formatted text (Markdown, HTML tables, LaTeX), structured
records (JSON), answers about a page, classifications, and readings across several pages. For each
capability, the site should say **whether fine-tuning with TRL improves it, what it needs, where it
works and where it doesn't**. The working hypothesis to test throughout:

- **Form is cheap, content is hard.** Valid JSON, no Markdown, a fixed marker vocabulary: constrained
  decoding or a few hundred examples. Right values, right checkbox, no invented fields: that is where
  fine-tuning has to earn its cost, and where it can fail.
- **Specializing can cost general abilities.** A model trained only to transcribe may stop following
  other instructions.

## Worked examples

| Project | What it shows | Data we may use | What we may publish |
|---|---|---|---|
| **GAM** (Grupo de Apoyo Mutuo, Guatemala), `../gam_cases`, `../gam_db` | Zero-shot Qwen3.6-27B on Della for transcription, page classification, form checkboxes, JSON extraction with quotes, record linkage; 25 hand-annotated documents, 294 + 956 volunteer-corrected pages, 42k form answers | everything, **locally only** (no API, outputs in the group-only GAM folders) | aggregate numbers for the whole archive; **examples, images links and quotes only from the 8 public cases** (`apjanco/gam_acceso`, archivogam.haverford.edu/en/acceso) |
| **NARA trainer**, `../nara_trainer` | TRL SFT + GRPO on Qwen3-VL-8B, multi-page series in, JSON out; a 32B teacher labels data for an 8B student; order-perturbation and single-page controls; `docs/lit_review.md` on format vs reasoning, LoRA, distillation, constrained decoding, RLVR | its results and code as reported in `docs/experiment_log.md` | results and lessons (U.S. government records; RG 85 has person-level material, so no person-level examples) |

Lessons already in hand from NARA (to verify against its logs before citing):
- A student trained on a teacher's labels learned the format (92% schema-valid held out), but the
  base model was *more* often schema-valid (97% vs 89%) — fine-tuning can lower format compliance.
- Low training loss said nothing about free generation; evaluation had to be separate.
- Domain fine-tuning without the sequence framing scored *worse* than base on dating (79.8% vs 96.4%).
- GRPO after SFT raised date agreement 71% → 76% (N=142), with a small loss of schema validity.
- Greedy decoding looped on digits; the student lacked the schema the teacher had in its prompt.

## Privacy rules for GAM work

- Local models only. Frontier comparisons use public material instead.
- Training sets, predictions and adapters live under `/scratch/gpfs/MM4/apjanco/gam_db/runs/trl/`
  (group-only, `umask 007`), never in this repo. Configs here reference paths and folder ids only.
- Docs carry aggregates; any example text, image or quote comes from the 8 public cases. Made-up
  illustrations otherwise.
- The 8 public cases are held out of all training, so they can be shown as test examples.

## Experiments

### 1. Does fine-tuning for transcription cost other abilities? (start now)

Models: Qwen3-VL-8B base; kept adapters `es_handwriting/n1000_s1`, `en_print/n1000_s1`,
`cremma_lines/n10000_s1`, `icelandic_print/qwen3vl8b_all`, `icelandic_lines/qwen3vl8b_n423_oicen519_cw`;
CHURRO-3B against Qwen2.5-VL-3B.

Battery (small samples, ~100 items each, public data):
- **Same pages, new format:** our own test pages with a prompt asking for JSON
  (`{"lines": [...]}`) or Markdown instead of plain text. Score: valid-JSON rate without constrained
  decoding, CER of the text inside, whether the model ignores the instruction and transcribes as trained.
- **Key-value extraction:** a receipt/form set with JSON references (CORD v2 or FUNSD). Field F1.
- **Document questions:** DocVQA validation sample (ANLS) and ChartQA (relaxed match; config exists).
- **Tables:** a small table-recognition sample (HTML/Markdown), scored by TEDS.
- **GAM public cases, JSON fields:** the `CaseFields` prompt from the workshop notebook on the 8 public
  cases, compared with `gam_acceso` (machine-made, so agreement only, not accuracy).

Then the same battery with constrained decoding (vLLM structured outputs) to separate format from content.
Cost: inference only, ~1–2 GPU-hours.

**Results (2026-12-15, `experiments/capability_retention.csv`).** LoRA at lr 1e-4 kept other abilities:
CORD field F1, table TEDS, DocVQA ANLS and ChartQA moved a few points at most (largest: Old Norse 8B,
CORD 0.83 → 0.76, TEDS 0.78 → 0.73). The one adapter at lr 5e-4 (CHURRO-3B, 844 Dutch pages) lost
them: CORD 0.70 → 0.005, TEDS 0.59 → 0, DocVQA 0.94 → 0.67, and it ignored JSON requests on 93–100% of
pages. Retrained at 1e-4 on the same 844 pages: CORD back to 0.695 (= base), DocVQA 0.926, ChartQA 0.72,
tables partly (0.44 vs base 0.59), at a small cost on Dutch (CER 0.221 vs 0.199). So the learning rate
caused the broad forgetting. But it still ignored JSON requests on 97–100% of transcription pages, so
that habit comes from the data, not the rate (the Icelandic CHURRO adapter ignored them on 0–3%). Fine-tuned models still give JSON on
unfamiliar pages but keep plain text on their own kind of page (CREMMA 10k: 83% ignored), with
transcription accuracy intact inside JSON. Off-domain transcription gets worse (CREMMA on Spanish
handwriting CER 0.52 → 0.74). Constrained-decoding pass still to do.

**Constrained pass (2026-12-16, `experiments/capability_retention_constrained.csv`).** xgrammar JSON
schemas (receipts, own-page JSON) and an HTML-table grammar. No change for models that already follow
the format (8B within 2 points). CHURRO tables +10–27 points (fewer runaways). The 5e-4 Dutch adapter
recovered much of the format (CORD 0.005 → 0.50, tables 0 → 0.60) but stayed below base (0.70 / 0.59).
On their own Dutch pages, both Dutch CHURRO adapters forced into JSON got much worse (CER 0.23–0.25 →
0.73–0.78, 63–70% hit the limit). Note: the grammar needs every stop token (Qwen: <|im_end|> and
<|endoftext|>), or answers can end mid-string.

### 2. Transcription with conventions: GAM pages (start now)

- **Data:** volunteer-corrected pages (956 versions in `gam_db`, 294 in `gam_cases` gold). Split by
  folder; the 8 public cases (63 corrected pages) go in the test set. First check the volunteers'
  conventions (markers, line breaks) and map them to one marker vocabulary.
- **Conditions:** Qwen3-VL-8B untrained with the convention prompt; Qwen3.6-27B zero-shot (existing
  `htr_v2` output, same pages); Qwen3-VL-8B fine-tuned on 100 / 250 / all training pages; image size
  1536 vs 2048 (median scan 5189×6652).
- **Measures:** CER; share of pages following the conventions (no Markdown, no English markers, no
  leaked reasoning); loop rate; lines with no counterpart in the reference (proxy for invented form
  labels from bleed-through); misnomer plausible-word and name errors.
- **Question it answers:** does a few hundred pages teach conventions and stop loops even where CER
  barely moves, and can an 8B match the 27B the project uses now?

**Results (2026-12-15, `experiments/gam_transcription.csv`; aggregates only).** Test: 165 pages, 60
from the 8 public cases. CER on words only (markers removed, whitespace flattened), mean / median:
27B zero-shot 0.142 / 0.093; 8B untrained 0.271 / 0.101; 8B + 250 pages 0.114 / 0.074; + all 472
pages 0.122 / 0.067; + 472 at 2048 px 0.112 / 0.069. Conventions: 27B-style markers ([firma], [sello])
on 27% of 27B pages vs 0–1% after fine-tuning; volunteer checkbox markers kept on 0% (27B), 49%
(untrained 8B), 77–86% (fine-tuned). Pages with CER > 0.5: 7 (27B), 15 (untrained), 2–5 (fine-tuned).
100 pages was not enough (mean 0.186). 2048 px gave no clear gain over 1536.
Lesson: the first round trained on volunteer text with long runs of non-breaking spaces; the models
learned to emit them and ran to the token limit on 13–21 pages, invisibly (stripped whitespace). Fixed
in `normalize_conventions`, and `predict.looks_like_loop` now flags whitespace loops. Clean the
training text before training: a general recommendation for the site.

### 3. Reading forms (later)

Checkbox and printed-question answers (42,421 `form_answer` rows with agreement across reads). Train
image → JSON of the form's answers on agreed reads; test on a hand-checked sample (references corrected
from model drafts: report with that caveat). Compare training the vision tower or not.

**Results (2026-12-16, `experiments/gam_forms.csv`).** 3,089 fully agreed training pages; 300 test pages
(13 public), 1,223 agreed answers. Marks exactly right / F1: untrained 31% / 0.45; 250 pages 49% / 0.63
(but only 77% of questions found); 1,000 pages 69% / 0.79; 3,089 pages (2 epochs) 73% / 0.82. JSON valid
on 299–300 of 300 pages for every model. Written answers 31% → 36% exactly right (single-read references).
A node (della-l04g7) hung twice in torch.cuda.set_device; excluded.

### 4. Classifying pages and documents (later)

Document type and page type from the 27B's labels (10,276 documents) to an 8B student; score on the 25
annotated documents. Teacher-student: where does the student match, where does it copy the teacher's
errors?

### 5. Structured extraction, one step or two (later)

Image → JSON vs transcription → JSON, and 8B student vs 27B teacher, against the 15 annotated folders
(victim and event F1, fate accuracy, quote anchoring rate). Caveat: annotations were corrected from model
drafts, so agreement leans optimistic. Multi-page input as in NARA where documents span pages.

### 7. Triage and verification on GAM (results 2026-12-16)

ocr-decision-0.8b on 990 clean 8B transcriptions: AUROC vs CER > 0.2 of 0.58–0.62 (loop / extra /
omission); the earlier GAM pilot on 27B text 0.64–0.67. Caught 48 of 49 first-round whitespace-loop pages
(omission), and flagged 47 of the other 389. "Printed form" question vs pages with form answers: AUROC
0.93 (818 pages). Useful for gross failures and routing, weak as a quality grade on this material.

### 6. Compact recognizer vs VLM on the same lines (start after 1)

Does a small line recognizer match the fine-tuned VLM adapters on line data, at a fraction of the cost?
This tests the "compact recognizer first, VLM when needed" step of the Kiessling workflow.

- Data: the existing line splits `cremma_lines` (medieval French) and `icelandic_lines` (Old Icelandic /
  Old Norse), with the same train/test split and the same text normalisation as the VLM runs.
- Models: kraken (not yet installed; separate venv to keep the project's dependencies clean), trained
  from scratch and fine-tuned from a public base model where one fits the script; PP-OCRv6 if
  its recognizer is released and trainable; against the VLM adapters already trained (qwen25vl3b
  cremma10000, qwen3vl8b oldnorse).
- Measures: CER and WER on the same test lines, training size curve (where data allows), GPU-hours to
  train, lines per second at inference, and failure types (loops and invented text should be near zero
  for CTC recognizers; check whether that holds).
- Where it may not work: page-level input (compact recognizers need segmented lines), abbreviations and
  normalisation conventions, and structured output, which they cannot produce. Report those limits, not
  only CER.
- Compute: kraken training on one GPU through Slurm, short jobs on gpu-test where they fit.

**Results so far (2026-12-16, `experiments/compact_recognizers.csv`).** Medieval French, 9,500 training
lines, 836 test lines, from scratch: kraken vgsl CER 0.070 (median 0.056), PP-OCRv6 small 0.074 (0.056),
vs Qwen3-VL-8B + 10k lines 0.060 (0.035), Qwen2.5-VL-3B + 10k 0.064 (0.039). PP-OCRv6 trained in about
38 min and read 29 lines/s one at a time (VLMs ~4.5 batched). Old Norse, 6,242 lines: PP-OCRv6 0.121
(median 0.082) vs Qwen3-VL-8B 0.096 (0.079); 21 vs 1.0 lines/s. kraken vgsl cancelled on Old Norse: full-
resolution crops (~5,200 px wide) made epochs take 1.7 h. Next: start from pretrained recognizers.

## Site changes

- New guidance page "Beyond plain text: what fine-tuning changes", one section per capability (what
  fine-tuning helps, what it needs, where it works, where it doesn't, how to measure), plus one step vs
  two, constrained decoding, valid-but-invented values.
- New case study: GAM (public cases for examples). Possibly a NARA case study for multi-page reasoning
  and GRPO.
- Literature pass framed around fine-tuning: KIE/form fine-tuning, distillation, forgetting after OCR
  fine-tuning, constrained decoding, RLVR for VLMs. Start from `nara_trainer/docs/lit_review.md` and
  re-verify.
- Use cases N7 (structured extraction from records, tables, forms) and N8 (questions about documents,
  classification). Scope sentences on index, why-trl, decide; a "Beyond transcription" section in
  related-work.
- Tooling: field-level JSON scoring in `predict.py`; multi-image examples and a GRPO path are candidates
  if experiments 4–5 need them.

## Practitioner sources: Daniel van Strien's posts and ocr-decision-0.8b

All 47 posts on https://danielvanstrien.xyz/ and the *AI Patterns for GLAM* chapters were read. They are
practitioner write-ups, not peer-reviewed. Cite them as such, by post, with the numbers they report.
Where a post agrees with our own runs, say so. Where it was never tested here, say that too.

### Where each insight goes

| Insight (source) | Page or experiment | What to add |
|---|---|---|
| 19 of 26 OCR models loop. A token-cap check plus zlib compression of the last 500 bytes caught 736 of 749 loops. A looped page needs a retry or another model; a cut-off page needs a higher limit. (ocr-loop-checks, Dec 2026) | whole-collection, kinds-of-errors | `predict.py` already has `looks_like_loop` and cites the post. Add the retry rule as a decision step and report our own loop counts next to his. |
| Open OCR is about 5× cheaper than 18 months ago; LightOnOCR-3-0.8B costs about $0.095 per 1,000 pages. Running better (keeping vLLM busy, images at 2,048 px) saved more than switching models. Blank pages trigger hallucinations. (ocr-cost-trend, Nov 2026) | whole-collection (cost), preparing-images, choosing-a-model | A cost paragraph with dated figures; "tune the run before changing the model"; blank-page filtering before transcription. |
| Headline benchmark scores mislead. Read them by check type (present, absent, order, hallucination). "Absent" checks reward leaving text out, which matters for conventions. Rankings change by collection; dense historical print has no clear winner. (ocr-old-scans, Jul 2026) | kinds-of-errors, choosing-a-model, conventions | Read scores by error type, which matches our error taxonomy. Test 2–3 models on 20–50 of your own pages before choosing. |
| Re-OCR costs about $0.002 per page; staff time is the real cost. Markdown vs ALTO output. (re-OCR, Feb 2026) | decide, whole-collection | "Test on 20–50 pages with 2–3 models" as the first step of the recommended workflow. |
| NuExtract3-4B with LoRA on about 430 index cards: field F1 0.24 → 0.89 in about 10 minutes for about $2. It also improved on unseen collections, the student beat the teacher on one field, and GRPO did not help. "The bottleneck is labelled data, not model size." (nuextract-index-cards, Jun 2026) | Beyond plain text (structured extraction), experiments 3 and 5 | The strongest outside case for fine-tuning structured output. Pair it with NARA's result (SFT lowered schema validity 97% → 89%) to show where it works and where it doesn't. Report the GRPO negative result next to NARA's GRPO date gain (71.0% → 76.1%). |
| Zero-shot first. Schema field types ("verbatim-string" vs "string"), one schema per card series, curator review, iterate the schema, fine-tune only if needed. (structured-records-from-cards, May 2026; AI Patterns ch. 6–7, 17) | Beyond plain text, decide | The workflow order for extraction. "Verbatim vs normalised" maps directly to GAM conventions (transcribe as written vs fill a field). |
| vLLM structured outputs gave zero parse errors in 8,949 calls; JSON fences break in other servers. (agent-sentiment and others) | Beyond plain text (constrained decoding), experiment 1 follow-up | Supports separating form from content: constrain the format, then measure what remains wrong. |
| Distillation: label with a large model, calibrate first, train a small one (DeepSeek → ModernBERT, F1 0.944; datatrove pipelines). | Beyond plain text (distillation), experiment 4 | A teacher → student recipe for page classification; NARA's 32B → 8B setup is the in-house example. |
| Random splits overstate scores by about 22 F1 points compared with splits by source. (agent-race-traces) | how-much-data / evaluation, experiment 2 | Split by folder or collection, as experiment 2 already does (public cases held out). Cite as outside support. |
| Shortcut learning, macro F1 (ch. 9); a tiny blank-card pre-filter removed 30–40% of cards (ch. 13); when extending a community model, keep base samples to avoid forgetting (ch. 14); rules vs LLM judge for evaluation (ch. 16). (AI Patterns for GLAM) | experiments 1 and 4, kinds-of-errors, whole-collection | Ch. 14 is the practical answer to experiment 1: mix base-task samples into training if retention matters. Ch. 13 supports triage before transcription. |
| Iconclass labels as JSON with TRL (2025); flyswot page flagging; sigmoid abstention for labelling. | experiment 4 | Prior GLAM classification with TRL. The Iconclass post reports no metrics, so cite it for method only. |
| ColPali retrieval over page images. | Beyond plain text (document questions) | A pointer only: retrieval is outside fine-tuning scope. |
| "Who Benefits" (2025): rights and who gains from GLAM data. | rights | One paragraph and a citation. |
| Label Studio annotation | data | Note that its hosted workflow assumes images can be shared, which GAM's cannot. |

Discrepancies to resolve before citing: AI Patterns ch. 16 gives 9,363 books in one place and 8,086
in another; the Iconclass post's base model is ambiguous (Qwen2.5-VL-3B or SmolVLM2-2.2B).

### ocr-decision-0.8b in the recommended workflow

Already in the repo: `verify.py` (loop / extra / omission / has_text checks), `predict.py --verify`,
`verify.py data` for training data, and `verify.py report` (AUROC in `docs/using-models.md`).
The plan is to make it a named step in one recommended workflow, used in three places:

1. **Before transcription (triage).** Blank pages, rotation, tables, figures, equations, handwriting,
   Fraktur, script and document type. Skip blank pages, fix rotation, and route tables and forms to an
   extraction prompt and handwriting to a handwriting model. This is the blank-card pre-filter from
   AI Patterns ch. 13 and the blank-page hallucination fix from ocr-cost-trend.
2. **Before training (data check).** `verify.py data` flags training pairs whose text does not match
   the image.
3. **After transcription (verification and routing).** `--verify` flags pages. A loop goes to a retry
   or another model. A cut-off page goes to a higher token limit. Extra text or omissions go to review
   or a larger model. This joins the loop-checks retry rule to Kiessling's segment → compact recognizer →
   VLM-when-needed workflow.

Caveats to state:
- In our own report it is much weaker on handwriting (es_handwriting any-check AUROC 0.788 vs 0.976 on
  en_print). The model card reports the same pattern: omission AUROC 0.82–0.84, and the handwriting
  question below base.
- Thresholds must be calibrated on your own test split. Our overall best any-check threshold was about
  0.26 (F1 0.827), but it varies by collection.
- Throughput from the model card: about 13 pages/s on an L4 and 73 on an RTX PRO 6000, so it is cheap
  compared with transcription.

Pages: `whole-collection` (the workflow diagram and routing), `using-models` (triage, not only
verification), `decide` (a workflow row), `kinds-of-errors` (which check catches which error).

### Proposed experiments

Experiment 6 (compact recognizer vs VLM) is now in the active list above.


- **7. Triage and verification on GAM (local only; done, see above).** Run ocr-decision-0.8b triage (blank, form vs
  narrative, handwriting) and post-transcription verification on GAM pages, scored against volunteer
  corrections. Does routing reduce the known problems (loops on 1,163 pages, invented labels from
  bleed-through)? Outputs go to `gam_db/runs/trl/`; only aggregates are published.
