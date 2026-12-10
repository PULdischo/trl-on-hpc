---
name: find-training-data
description: Find openly available handwritten or printed text recognition (HTR/OCR) training data for given languages, periods, scripts or document types, in CHURRO-DS (Hugging Face) and the HTR-United catalog, and write a trl-on-hpc training config for it. Use when someone asks what training data exists for e.g. "16th-century Spanish notarial documents", "medieval Latin manuscripts", "Hebrew print", or wants to fine-tune a transcription model for a collection and needs more ground truth.
---

# Find training data for a language and period

This repo includes `find_data.py`, which searches two collections:

- **CHURRO-DS** (`stanford-oval/churro-dataset`): ~100K page images with transcriptions, 155 collections, 46+ languages, 22 centuries. **Research use only.** Rows have `main_language` (English names), `languages`, `main_script`, `document_type` (`print` / `handwriting`). There is no date column: years are *estimated* from each page's description, and only about 30% of pages have one. Date ranges per collection are therefore approximate.
- **HTR-United** (htr-united.github.io): ~140 ALTO / PAGE XML datasets with languages (ISO 639-3), date ranges (`notBefore`/`notAfter`), script type (manuscript / typed), volume and license. Hosted on GitHub, Zenodo and elsewhere.

## Steps

1. **Turn the request into search terms.** Work out:
   - languages: English names (`French`) or ISO 639-3 codes (`fra`). Historical varieties are added automatically (French → fra, frm, fro). For a language not in the `LANGUAGES` table in `find_data.py`, pass its ISO 639-3 code.
   - period: `--from YEAR --to YEAR`, or `--century N`. Translate period names yourself: "medieval" ≈ 500–1500, "early modern" ≈ 1500–1800.
   - `--type handwriting` or `--type print`, if the user said so.
   - `--script` (e.g. `Hebrew`, `Arabic`, `Fraktur`, `Latn`), if relevant.
   - `--search WORD` for a genre or topic ("notarial", "letter", "charter", "newspaper"). It searches titles and descriptions, which are sparse, so run it both with and without `--search` and compare.

2. **Run the search** from the repo root, on a login or vis node (internet is needed; the CHURRO index is built once into `data/catalogs/` in about a minute):

   ```bash
   python find_data.py --language Spanish --from 1500 --to 1700 --type handwriting
   ```

   Add `--json` to get machine-readable results. If nothing matches, widen the search step by step: drop `--search`, widen the period, add `--include-undated`, add neighbouring languages or scripts. Tell the user what you widened.

3. **Report back** in a short table per source: collection or dataset, language, estimated years, type, size (pages or lines), license, and how to download it. Then give a recommendation, considering:
   - **Fit**: same script and hand or typeface family matters more than same language. A 1600 Spanish notarial hand is closer to Portuguese notarial hands of the same time than to 1850 Spanish print.
   - **Size**: use the measured learning curves in `docs/guidance/how-much-data.md`. In short: print gains most within ~250 pages; handwritten pages were still improving at 1,000; line-level data (from ALTO/PAGE) goes furthest per transcribed page (1,000 lines ≈ 35 pages gave a median CER of 10.5% on medieval manuscripts). If CHURRO-DS covers the language and period, suggest trying `stanford-oval/churro-3B` untuned first.
   - **License**: CHURRO-DS is research use only, and HTR-United datasets each have their own license (usually CC-BY or CC-BY-SA). Say this clearly if the user's project may be commercial or may redistribute the model.
   - **Download size**: `find_data.py` reports how many of CHURRO's 107 data files the matches occupy. Prefer subsets that don't need tens of GB unless the user wants them.
   - **Evaluation**: suggest keeping the user's own documents as the test set. It's the only test that shows whether the model works on their material.

4. **If the user wants to train**, write a config:

   ```bash
   python find_data.py <same options> --write-config configs/<short_name>.yaml
   ```

   The config downloads only the CHURRO files needed (`data_files`), keeps only the matching collections (`filters`), and lists matching HTR-United datasets as commented-out sources. Then:
   - Download HTR-United datasets the user picks (`git clone --depth 1 <url> data/<name>` or `python fetch.py zenodo <doi> data/<name>`), and move their block into `data.sources` with the right `path:`. Set `unit:` (`page` to match CHURRO's whole-page examples, or `line`).
   - If the user has their own eScriptorium export, add it as another `source: xml` entry.
   - Check the model and batch settings against the user's GPU (see `docs/getting-started.md`, "Choosing a GPU"). Whole pages need more memory than lines.
   - Tell the user the next commands: `python fetch.py config configs/<name>.yaml` on the login node, then a baseline (`sbatch predict.slurm configs/<name>.yaml --no-adapter --limit 100`) and `sbatch train.slurm configs/<name>.yaml`.

## Notes

- Don't download large data or submit jobs without asking. Searching is fine.
- On Princeton's Della, follow the cluster rules in `docs/index.md` ("How it works"): downloads on the login/vis node, GPU work only through Slurm.
- `churro_output: text` (the default) trains the model to write plain text. Use `churro_output: xml` only to train a model that writes CHURRO's `<HistoricalDocument>` XML, for example to continue training `stanford-oval/churro-3B`. Then set `system_prompt: "Transcribe the entirety of this historical document to XML format."`, which is the prompt CHURRO-3B uses.
