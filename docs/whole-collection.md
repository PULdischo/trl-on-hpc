---
use_cases: [N2]
---

# Transcribe a whole collection

Once your model reads your test pages well enough, the next job is often much larger:
thousands of pages. One prediction job would take days. Here you split the work over
several jobs that run at the same time, and make the work safe to restart.

In this guide, you will:

- estimate how many GPU-hours your collection needs,
- run the transcription as a Slurm job array,
- resume after a job runs out of time,
- check the output without reading every page.

**Prerequisites**

- A trained adapter that you have scored on your test split, as in the
  [walkthrough](walkthrough.md).
- Your images in one folder (see [Prepare your images](preparing-images.md)), or, for a
  line-level model, the pages segmented into lines in ALTO or PAGE XML (see
  [Correct in eScriptorium](escriptorium.md)).

## Step 1: Estimate the time

These are the speeds we measured on one A100 GPU, with the default batch size of 8:

| Model | Lines (seconds per line) | Whole pages (seconds per page) |
|---|---|---|
| Qwen3-VL-8B + adapter | 0.22 (0.11–0.9) | 27 (1–85) |
| Qwen2.5-VL-3B + adapter | 0.24 | 25–30 |
| CHURRO-3B + adapter | – | 35 (12–56) |

Speeds are medians, with the range in brackets, over the test sets of our
[experiments](guidance/how-much-data.md) (December 2026; Transformers 5.27). Pages vary
most because time grows with the length of the text: a page with a few lines takes a
second, a dense page of small print over a minute.

To estimate your collection, multiply:

- **Line-level model:** pages × lines per page × 0.22 s. For example, 10,000 pages of
  30 lines take about 66,000 s, or **18 GPU-hours**.
- **Page-level model:** pages × 27 s. The same 10,000 pages take about **75 GPU-hours**.

/// tip | Run the model better before you look for a cheaper one
Daniel van Strien timed eight open OCR models on the same 850 pages
([November 2026](https://danielvanstrien.xyz/posts/2026/ocr-cost-trend/)). Reading 1,000
pages fell from $0.51 with an April 2025 model to $0.095 with LightOnOCR-3-0.8B. But for one
model, running it better (a vLLM server kept busy, pages fitted to 2,048 px, a faster GPU)
cut the cost about four times, more than switching to the newest model did. Full-size scans
cost 1.3–4.2 times more than fitted ones. Our scripts use Transformers, not vLLM, so the
times above are not the fastest these models can run.
///

Better still, measure your own speed: run one job on a folder of 100 of your pages, and
divide its run time by 100. The progress bar at the end of the job's log in `logs/` shows
the run time.

/// note | Compare with an API
Sent to a frontier model, a page of Dutch archival handwriting used about 2,400 input and
1,100 output tokens with Claude Opus 5.5 (December 2026). Multiply by your page count and
the provider's current prices, and remember that you may only send material whose rights
allow it (see [Rights, privacy and publishing](guidance/rights.md)).
///

## Step 2: Split the work over a job array

A *job array* is one `sbatch` command that starts several copies of the same job. With
`--array=1-8`, `predict.slurm` gives each of 8 jobs every 8th file: job 1 takes files 1, 9,
17..., job 2 takes files 2, 10, 18..., and so on. Run it from the repository folder on the
login node.

For a page-level model and a folder of images:

```bash
sbatch --array=1-8 --time=04:00:00 predict.slurm <config.yaml> --adapter outputs/<run>/final --images <folder>
```

For a line-level model and ALTO or PAGE XML:

```bash
sbatch --array=1-8 --time=04:00:00 predict.slurm <config.yaml> --adapter outputs/<run>/final --xml <xml-folder>
```

Replace:

- `<config.yaml>` with the config you trained with, so the prompt and image size match.
- `<run>` with the name of your training run.
- `<folder>` or `<xml-folder>` with your pages.

```text
Submitted batch job 4812233
```

Choose the number of jobs and the time limit together. The 10,000 pages above need 75
GPU-hours as pages; 8 jobs of about 9.5 hours each, or 20 jobs of about 4 hours. Shorter
jobs often start sooner. Leave a margin: a job that runs out of time stops where it is,
and you resume it in Step 3.

What each job writes:

- **`--images`**: a `.md` file next to each image (`0001.md` next to `0001.jpg`), plus
  `predictions/<config>__<run>__images__shard3of8.jsonl` with every answer and its token
  count.
- **`--xml`**: a copy of each XML file in `<xml-folder>_transcribed/`, with the text of
  every line filled in, and a `.jsonl` file per job. Change the output folder with
  `--xml-out`.

Watch the jobs with:

```bash
squeue -u <YourNetID>
```

/// warning | Don't run more jobs than you need
Each job waits in the queue and loads the model before it reads a page. Twenty jobs on
50 pages spend more time on that than on reading. Aim for jobs of at least an hour.
///

## Step 3: Resume after a time-out

In an array, every job already skips the files that have output: a `.md` file for an
image, or an output XML file for a page. To finish the work, submit the same command
again. Each job then does only the files still missing:

```bash
sbatch --array=1-8 --time=04:00:00 predict.slurm <config.yaml> --adapter outputs/<run>/final --images <folder>
```

```text
Skipping 1180 image(s) that already have a .md file
```

If you add pages to the folder later, run the same command once more.

/// note | Outside a job array
A single job gets the same behavior with `--skip-done`. To split the work by hand, give
each job `--shard 3/8` (this job takes every 8th file, starting with the 3rd).
///

## Step 4: Check the output

You can't read 10,000 pages, but you can find the ones most worth reading:

- **Blank pages.** Models invent text for blank pages: in van Strien's test, one answered 24
  blank pages with "The quick brown fox", another wrote made-up tables
  ([ocr-cost-trend](https://danielvanstrien.xyz/posts/2026/ocr-cost-trend/)). `--verify`
  asks whether the page has text at all (`has_text`); check the pages where it says no
  before you keep their transcription. The same small model can also sort pages before you
  transcribe them: in the GAM project, its answer to "Is this page a printed form?" separated
  form pages from the rest with an AUROC of 0.93 on 818 pages (judged against the pages where
  the project's own pipeline had found form questions), enough to send forms to a different
  prompt. `verify.py` does not ask page-type questions yet.

- **Loops and cut-offs.** The `.jsonl` files mark every answer that hit `max_new_tokens`.
  Find them with:

    ```bash
    grep -h '"hit_max_new_tokens": true' predictions/*__shard*.jsonl | wc -l
    ```

    Compare the count with what you saw on your test split. Many more on line-level output
    usually means `max_new_tokens` is too low for your longest lines. Each such answer is
    also marked `"loop"` or not. The two need different fixes: "A looped page needs a retry
    or a different model. A cut-off page needs a higher limit"
    ([van Strien, 2026](https://danielvanstrien.xyz/posts/2026/ocr-loop-checks/), where 19 of
    26 OCR models looped on at least one of 2,165 pages). Retry loops with `retry_loops`; send
    cut-off pages through again with a higher `max_new_tokens`.

- **Hallucinated or missing text.** Add `--verify` to the command in Step 2, and each
  page is checked against its image. See
  [Check transcriptions without ground truth](using-models.md#check-transcriptions-without-ground-truth-optional).
- **A random sample.** Read 20–50 pages chosen at random, from different parts of the
  collection. A model that reads one hand or one decade well can do worse on another;
  in our [Dutch case study](case-studies/dutch-archives.md), a model trained on one
  archive read another worse than the untrained model.

## Next steps

- Measure the speed on 100 pages, then size the array so each job runs for one to a few
  hours.
- If a job runs out of time, submit the same command again: finished files are skipped.
- Check loops, run `--verify`, and read a random sample before you rely on the output.

Then go on to:

- [Correct in eScriptorium](escriptorium.md), to correct line-level output and train
  again on the corrections.
- [Rights, privacy and publishing](guidance/rights.md), before you share the
  transcriptions or the model.
