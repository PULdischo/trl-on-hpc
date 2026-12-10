# Use the fine-tuned model

```bash
# Transcribe a folder of new images (writes 0001.md next to 0001.jpg, as in vlms-on-hpc)
sbatch predict.slurm configs/htr_folder_example.yaml --adapter outputs/htr_folder_example/final --images new_img/

# Merge the adapter into the base model, e.g. to serve it with vLLM in vlms-on-hpc
python merge.py outputs/htr_folder_example/final merged/my-htr-model

# Share it on the Hugging Face Hub (login node; private unless you add --public).
# Run `hf auth login` once first.
python fetch.py to-hub outputs/htr_folder_example/final <hf-username>/my-htr-adapter
```

The adapter in `outputs/<run>/final` is small (tens of MB). It only works together
with the base model named in its config.

### Check transcriptions without ground truth (optional)

On new images there is no reference to compute a CER against, but two kinds of
failure can still be found:

- **Loops and cut-offs.** Every answer that reaches `max_new_tokens` is marked in
  the predictions file, and its last 500 characters are compressed to tell the two
  apart ([method](https://danielvanstrien.xyz/posts/2026/ocr-loop-checks/)).
  A *loop* (`… BAD EMS BAD EMS BAD EMS`) compresses very well. To fix loops
  automatically, add `predict: {retry_loops: {no_repeat_ngram_size: 12}}` to the
  config: answers that end in a loop are generated again with that setting, and all
  other answers are left alone. (Setting it for every answer with `predict: {generate:
  ...}` also works for plain-text models, but it damages models that write XML, such
  as CHURRO-3B, whose tags legitimately repeat.) A *cut-off* page is just too long:
  raise `max_new_tokens`, or transcribe it by region (`unit: region`).
- **Hallucinated, missing or looping text.** Add `--verify` and each transcription
  is checked against its page image with ocr-decision-0.8b (as above). The flagged
  pages are listed, worst first, so you know which ones to review:

```bash
sbatch predict.slurm configs/my.yaml --adapter outputs/my/final --images new_img/ --verify
# or afterwards, on any predictions file:
sbatch --qos=gpu-test verify.slurm predictions predictions/my.jsonl --config configs/my.yaml
```

Scores are probabilities, but they are calibrated so that clear answers sit near
0.15 or 0.85, not 0 or 1. The default threshold is 0.5 (0.25 for `blank`, because
handwritten pages get lower "is there text?" scores); change it with
`verify: {threshold: 0.6}` (or per check: `{threshold: {omission: 0.6}}`). To pick a
threshold for your material, run `--verify` on your test split, where CER is known,
and `python verify.py report predictions/*.verify.jsonl` shows how well each check
separates good from bad pages and suggests a threshold.

How well it worked on the experiment's predictions ([Usage](guidance/how-much-data.md);
AUROC: 1.0 = perfect ranking, 0.5 = chance):

| | English print (720 pages) | Spanish handwriting (720 pages) |
|---|---|---|
| Finds repetition loops | 0.98 | 0.99 |
| Finds pages with CER > 0.2 (any check) | 0.98 | 0.79 |
| Best `loop` threshold | 0.75 | 0.25 |

It is reliable for loops, and for hallucinated or missing text on print. On
handwriting it is a rough guide. The best threshold also varies a lot between
collections, so calibrate on your own test pages. On the training data, it found
a CREMMA page whose transcription starts with a line that is not on the image.

### What is saved with the adapter

`outputs/<run>/final` also records what the model learned from, so you and others
can reproduce or audit it. It holds references only, never the images or text:

- `train_config.yaml`: the config you trained with.
- `training_data.json`: every data source, with the exact version used (Hugging
  Face commit, Git commit of an HTR-United clone, Zenodo DOI), its license and
  authors where known, the filters applied, and how many examples went into each split.
- `training_data.jsonl`: one line per example in train, eval and test, e.g.
  `{"split": "train", "source": 0, "example_id": "codea/1234"}` for CHURRO, or
  `{"split": "test", "source": 1, "file": "bnf_fr_1728/f10.xml", "box": [...]}` for a line from XML.
  Use it to check that no test page was trained on, or to compare two models fairly.
- `README.md` (the model card) gets a *Training data* table with links and licenses,
  so it is published along with the adapter by `fetch.py to-hub`.

Local data that isn't from a public source (your own export) is listed by its path
only. If your data is sensitive, check the file names before publishing.
