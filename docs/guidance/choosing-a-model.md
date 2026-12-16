---
use_cases: [M2, M7, N5, N6]
---

# Which model? Bigger open models and frontier APIs

Is a bigger open model worth the extra GPU time? Does a commercial model, such as Claude,
Gemini or GPT, already read your material well enough? We compared them on the same test
items as our [learning curves](how-much-data.md).

**In short:** bigger open models barely helped. A specialist trained on historical
documents (CHURRO-3B) beat every general open model. Frontier models read ordinary
handwriting best with no training, but a model fine-tuned on your own transcriptions wins
when your conventions are unusual.

We compared other models on the same test items. With no training, we ran
three larger open models and three frontier models through the Princeton AI
Sandbox. The frontier models were given either no examples or 3 transcribed
example pages in the prompt (k=3). Qwen3-VL-8B was also fine-tuned on one point
of each curve. The table gives the median CER (lower is better); *failed* counts pages that looped,
were cut off, came back empty or were refused (out of 60). The full table is in
`experiments/size_results.csv`, and the design is in `experiments/CASE_STUDIES_PLAN.md`.

| Model | Spanish handwriting | failed | English print | failed | Medieval lines |
|---|---|---|---|---|---|
| Qwen2.5-VL-3B, untrained → fine-tuned* | 0.49 → 0.37 | 13 → 12 | 0.044 → 0.028 | 11 → 12 | 0.31 → **0.103** |
| CHURRO-3B (specialist), untrained | 0.17 | 5 | **0.009** | 12 | – |
| **Qwen3-VL-8B**, untrained → fine-tuned* | 0.335 → 0.325 | 15 → 20 | 0.030 → 0.020 | 13 → 12 | 0.28 → **0.108** |
| Qwen3.8-27B, untrained | 0.40 | 18 | 0.033 | 11 | 0.29 |
| Qwen4-35B-A3B (MoE), untrained | 0.37 | 11 | 0.034 | 13 | 0.36 |
| Claude Opus 5.5, k=0 / k=3 | 0.163 / 0.147 | 1 / 0 | 0.024 / **0.009** | 1 / 0 | 0.111 / **0.103** |
| Gemini 3.1 Pro (preview), k=0 / k=3 | 0.143 / **0.139** | 0 / 1 | 0.037 / 0.031 | **13** / 7 | 0.158 / 0.133 |
| GPT-6.2, k=0 / k=3 | **0.140** / 0.142 | 0 / 0 | 0.033 / 0.025 | 0 / 0 | 0.171 / 0.158 |

\* fine-tuned on 100 Spanish pages, 50 print pages or 1,000 lines. Medieval lines: the 200
lines the API models were given. k=3 rows for pages: 30 pages.

## What we found

- **Bigger open models don't help much.**
  - Qwen3-VL-8B reads better than Qwen2.5-VL-3B with no training (Spanish
    handwriting 0.335 vs 0.49), trains as fast, and fits on a 40 GB A100.
  - The 27B and 35B models were no better than the 8B, and took 4–5× as long
    per page (52–81 s vs 15 s).
  - After fine-tuning, the 8B and the 3B end up in the same place
    (lines 0.108 vs 0.103).
- **A specialist beats size.**
  - CHURRO-3B, trained on historical documents, beat every general open model
    up to 35B on Spanish handwriting and on print.
- **Frontier models read handwriting best with no training, and rarely fail.**
  - On Spanish handwriting, all three (0.14–0.16) beat CHURRO-3B (0.17), and
    beat the 3B fine-tuned on 1,000 pages (0.24).
  - Every open model looped or was cut off on 11–20 of 60 handwritten pages.
    The frontier models failed on 0–1.
- **On medieval lines, only Claude matched a model fine-tuned on 1,000 lines.**
  - Transcription conventions (abbreviations, special characters) are learned
    from your data. 3 examples in the prompt helped every API model, but not
    enough for Gemini or GPT to catch up.
- **Gemini refused 12 of 60 English print pages.**
  - The pages are 19th-century and public domain, but Gemini flagged them as
    "recitation" of copyrighted text. Check refusals if you send printed books
    to an API.

## Recommendations

These are summed up, with the case studies, in the [decision guide](decide.md).

1. **Default to Qwen3-VL-8B** for fine-tuning. The example configs use it,
   with `target_modules: preset:language+vision`.
2. **Try a specialist first.** If CHURRO-DS covers your material, start with
   CHURRO-3B ([Route C](../walkthrough.md#route-c-both-measured-on-your-own-pages) of the walkthrough).
   On Dutch archival handwriting, CHURRO-3B fine-tuned on all 844 pages was the best model we
   trained ([case study](../case-studies/dutch-archives.md)).
3. **Run a frontier model on 20–50 of your test pages before you transcribe
   hundreds**, with `api_predict.py` (see below).
   - If it is already good enough and your material may be sent to an API,
     that may be all you need.
   - Fine-tuning pays off when:
     - your conventions are specific: diplomatic transcription, abbreviations,
       special characters (on [Old Norse](../case-studies/old-norse.md), 8 pages beat
       every frontier model; on ordinary [Dutch archival](../case-studies/dutch-archives.md)
       handwriting, GPT-6.2 beat 500 pages of fine-tuning);
     - you have many pages to transcribe (cost and time per page);
     - your material cannot leave the cluster;
     - you need a model that will not change under you. API models are
       updated without notice, and "preview" models disappear.
4. **Use `retry_loops`** with local models on whole pages. Loops are the main
   way they fail.
5. **Try two or three models on the same 20–50 pages, and read the results by kind of
   error.** That is also van Strien's advice for re-OCR projects, where compute now costs
   about $0.002 a page and "staff time, pipeline building, and quality checking remain the
   real costs" ([February 2026](https://danielvanstrien.xyz/posts/2026/re-ocr-collections/)).
   A single headline score can mislead: on a benchmark of old scans, checks that reward
   leaving boilerplate out ranked a model that dropped text above one that read the page
   more completely ([July 2026](https://danielvanstrien.xyz/posts/2026/ocr-old-scans/)).
   For dense historical print, "no model is clearly best"
   ([November 2026](https://danielvanstrien.xyz/posts/2026/ocr-cost-trend/)). See
   [Fine-tuning and the kinds of errors](kinds-of-errors.md).

## Compare frontier models on your own pages

- [`api_predict.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/api_predict.py) sends the test split of any config to
  API models and scores the answers exactly like `predict.py`.
- It runs on a login or vis node (internet, no GPU). Put your Princeton AI Sandbox key in
  a file called `.env` as `AI_SANDBOX_KEY=...`. Git ignores `.env`; run `chmod 600 .env`
  so only you can read it.
- Each item goes to all models at once, so a budget limit cuts all models
  off at the same point. Re-running resumes where it stopped.

```bash
python api_predict.py run configs/my_pages.yaml \
    --model claude-opus-5-5 --model gpt-6.2-sol --model gemini-3.1-pro-preview \
    --shots 0 --shots 3 --limit my_pages=50
```

`--limit my_pages=50` sends a random sample of 50 test items for the config `my_pages`, instead of all of them. Afterwards, send again the answers that
hit the token limit, with a higher one:

```bash
python api_predict.py run configs/my_pages.yaml --model ... --redo-capped --max-tokens 16384
```

/// warning | Only send material you may share
The Princeton AI Sandbox is an enterprise account, and research datasets such as CHURRO-DS
can be scored through it. Check your own material's terms first: archive or donor
agreements, embargoes and personal data may rule out any outside service. Images whose
reuse terms are unknown are safer kept on the cluster. See
[Rights, privacy and publishing](rights.md).
///

Our run (about 1,700 requests, 4.2M input and
0.8M output tokens) stayed well within the Sandbox's $250/month limit. The open-model
runs took 10.5 A100-hours (`experiments/model_size.py`).
