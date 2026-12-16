---
use_cases: [N5]
---

# Use the fine-tuned model

Training leaves you with an *adapter* in `outputs/<run>/final`: the small set of weights
that training changed (typically 50–200 MB). It only works together with the base model
named in its config, which the scripts load for you.

In this guide, you will:

- transcribe a folder of new images with your adapter,
- merge the adapter into the base model, or share it on the Hugging Face Hub,
- find failed transcriptions on new pages, where there is no ground truth to score
  against,
- see what is recorded with the adapter so others can reproduce your model.

## Transcribe new images

Submit a prediction job with `--images` and a folder of page or line images. It writes a
`.md` file with the transcription next to each image (`0001.md` next to `0001.jpg`), the
same layout that vlms-on-hpc uses:

```bash
sbatch predict.slurm configs/htr_folder_example.yaml --adapter outputs/htr_folder_example/final --images new_img/
```

Use the same config you trained with, so the prompt and image size match what the model
learned.

## Merge or share the adapter

To serve the model with vLLM in vlms-on-hpc, merge the adapter into a full copy of the
base model:

```bash
python merge.py outputs/htr_folder_example/final merged/my-htr-model
```

To share the adapter on the Hugging Face Hub, run this on the login node. Run
`hf auth login` once first. The repository is private unless you add `--public`:

```bash
python fetch.py to-hub outputs/htr_folder_example/final <hf-username>/my-htr-adapter
```

Replace `<hf-username>` with your Hugging Face user or organization name.

## Check transcriptions without ground truth (optional)

On new images there is no reference to compute a CER against, but two kinds of failure
can still be found.

### Loops and cut-offs

Every answer that reaches `max_new_tokens` is marked in the predictions file. Its last 500
characters are compressed to tell two cases apart
([method](https://danielvanstrien.xyz/posts/2026/ocr-loop-checks/)):

- A **loop** repeats itself (`… BAD EMS BAD EMS BAD EMS`), so it compresses very well.
  To fix loops automatically, add this to the config:

    ```yaml
    predict:
      retry_loops: {no_repeat_ngram_size: 12}
    ```

    Answers that end in a loop are generated again with that setting; all other answers
    are left alone.

- A **whitespace loop** writes spaces or other invisible characters until the token limit.
  They are stripped from the saved answer, which then looks short rather than repetitive. An
  answer that reached the limit with fewer than one visible character for every two tokens
  is counted as a loop and retried like the others. If you see many, look for invisible
  characters in your training text (see [Check your training data](data.md#check-your-training-data-optional)).

- A **cut-off** page is too long for the token limit. Raise `max_new_tokens`, or
  transcribe it by region (`unit: region`).

/// note | Why retry only the loops?
Setting `no_repeat_ngram_size` for every answer, with `predict: {generate: ...}`, also
works for plain-text models. But it damages models that write XML, such as CHURRO-3B,
whose tags legitimately repeat.
///

### Hallucinated, missing or looping text

Add `--verify`, and each transcription is checked against its page image with
[ocr-decision-0.8b](https://huggingface.co/davanstrien/ocr-decision-0.8b), the same small
checker that `verify.py data` uses on [training data](data.md#check-your-training-data-optional).
The flagged pages are listed worst first, so you know which ones to review:

```bash
sbatch predict.slurm configs/my.yaml --adapter outputs/my/final --images new_img/ --verify
```

You can also check any predictions file afterwards:

```bash
sbatch --qos=gpu-test verify.slurm predictions predictions/my.jsonl --config configs/my.yaml
```

Scores are probabilities, calibrated so that clear answers sit near 0.15 or 0.85 rather
than 0 or 1. The default threshold is 0.5, and 0.25 for `blank`, because handwritten pages
get lower "is there text?" scores. Change it with `verify: {threshold: 0.6}`, or per check
with `{threshold: {omission: 0.6}}`.

To pick a threshold for your material, run `--verify` on your test split, where the CER is
known. Then `python verify.py report predictions/*.verify.jsonl` shows how well each check
separates good pages from bad ones, and suggests a threshold.

This is how well it worked on the predictions from our
[learning-curve experiment](guidance/how-much-data.md). The score is AUROC: 1.0 means
every bad page ranked above every good one, and 0.5 is chance.

| | English print (720 pages) | Spanish handwriting (720 pages) |
|---|---|---|
| Finds repetition loops | 0.98 | 0.99 |
| Finds pages with CER > 0.2 (any check) | 0.98 | 0.79 |
| Best `loop` threshold | 0.75 | 0.25 |

It is reliable for loops, and for hallucinated or missing text on print. On handwriting it
is a rough guide. The best threshold also varies a lot between collections, so calibrate
it on your own test pages. On training data, it found a CREMMA page whose transcription
starts with a line that is not on the image.

## What is saved with the adapter

`outputs/<run>/final` also records what the model learned from, so that you and others can
reproduce or audit it. It holds references only, never the images or text:

- `train_config.yaml`: the config you trained with.
- `training_data.json`: every data source, with the exact version used (Hugging Face
  commit, Git commit of an HTR-United clone, Zenodo DOI), its license and authors where
  known, the filters applied, and how many examples went into each split.
- `training_data.jsonl`: one line per example in train, eval and test, for example
  `{"split": "train", "source": 0, "example_id": "codea/1234"}` for CHURRO, or
  `{"split": "test", "source": 1, "file": "bnf_fr_1728/f10.xml", "box": [...]}` for a line
  from XML. Use it to check that no test page was trained on, or to compare two models
  fairly.
- `README.md`, the model card, gets a *Training data* table with links and licenses, so
  `fetch.py to-hub` publishes it along with the adapter.

/// warning | Check file names before publishing
Local data that isn't from a public source, such as your own export, is listed by its
path only. If your data is sensitive, check those paths before you publish the adapter.
///

## Next steps

- Transcribing a whole collection? See [Transcribe a whole collection](whole-collection.md)
  to split the work over a job array, and use `--verify` to find the pages most worth
  checking.
- Working in eScriptorium? See [Correct in eScriptorium and train again](escriptorium.md).
- Before you share a model, read [Rights, privacy and publishing](guidance/rights.md).
- Using the model on a different archive or hand? Score it there first: in our
  [Dutch case study](case-studies/dutch-archives.md#does-a-model-trained-on-one-archive-read-another),
  a model fine-tuned on one archive read another worse than the untrained model.
