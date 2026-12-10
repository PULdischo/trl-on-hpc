# Walkthrough: a transcription model from eScriptorium or CHURRO

This section follows one example from start to finish. Say you transcribe
16th–17th-century Spanish letters in [eScriptorium](https://escriptorium.inria.fr)
and want a model that reads them. Replace the language and period with your own.
There are three routes:

| Route | You have | The model trains on | Best when |
|---|---|---|---|
| [A](#route-a-your-escriptorium-transcriptions) | pages transcribed in eScriptorium (or Transkribus) | your own lines or pages | you have at least ~10 checked pages (≈ 250 lines) |
| [B](#route-b-no-transcriptions-yet-start-from-churro-ds) | few or no transcriptions | pages from CHURRO-DS | CHURRO-DS covers your language, period and script |
| [C](#route-c-both-measured-on-your-own-pages) | some transcribed pages | your pages + CHURRO-DS pages | you want more training data than you have transcribed |

The example configs fine-tune **Qwen3-VL-8B**. Before you transcribe hundreds of pages, check
[Which model?](guidance/choosing-a-model.md): a specialist (CHURRO-3B) or a
frontier model may already read your material well enough.

Every route scores the model *before* and *after* training on the same test pages,
so you can tell whether training helped. The numbers in
[Usage](guidance/how-much-data.md) tell you what to expect.

### Route A: your eScriptorium transcriptions

**1. Export.** In eScriptorium, open the document and select the pages whose
transcription you have checked. Half-finished pages teach the model mistakes. Click
*Export*, choose **ALTO** (or PAGE), choose which transcription to export if
the document has several, and tick **Include images**. From Transkribus, export
PAGE XML with images.

**2. Copy it to the cluster** and unzip it under `data/`. Upload the zip with the
*Files* app on [mydella](https://mydella.princeton.edu) /
[myadroit](https://myadroit.princeton.edu), or from your computer:

```bash
scp export_doc12_letters_alto.zip <YourNetID>@della.princeton.edu:/scratch/gpfs/<YourNetID>/trl-on-hpc/data/
```

```bash
# on the cluster
cd /scratch/gpfs/$USER/trl-on-hpc
unzip data/export_doc12_letters_alto.zip -d data/letters
```

Each page is one XML file next to its image. Several documents can go in sub-folders
of `data/letters`.

**3. Lines or pages?** The model can learn from single lines cut out of the page,
or from whole pages:

| | `unit: line` | `unit: page` |
|---|---|---|
| Accuracy per transcribed page | **higher**: 1,000 lines (~35 pages) gave a median CER of 10.5% on medieval manuscripts | lower: 1,000 handwritten pages gave 24% |
| Training time | fast: ~0.26 s per line per epoch | ~1.8 s per page per epoch |
| Using the model on new documents | needs the pages segmented into lines first | reads whole page images directly (`--images`) |

Start with lines if you have them. `configs/escriptorium_lines.yaml` is set up for
lines, with the settings measured in [Usage](guidance/how-much-data.md). For
pages, change `unit: line` to `unit: page`, and copy the `training` and `predict`
settings from `configs/escriptorium_plus_churro.yaml`.

**4. Make a config and check what it reads.** This runs on the login node and uses no GPU:

```bash
cp configs/escriptorium_lines.yaml configs/letters.yaml
# edit configs/letters.yaml: data.path: data/letters, training.output_dir: outputs/letters
python data.py configs/letters.yaml
```

For an export of 64 pages, it prints something like:

```
Read 64 pages. Examples (lines): train=1690 from 55 pages, eval=58 from 3 pages, test=176 from 6 pages
--- train example 0: checks/preview/letters/train_0.jpg
prompt:   Transcribe this line of text exactly as written.
response: muy magnifico señor
```

Check three things. Are the page and line counts what you expect? If there is a
`Skipped N XML file(s)` warning, see [Troubleshooting](reference/troubleshooting.md). Do the saved
images in `checks/preview/letters/` show whole lines, with the neighbouring lines
whited out? Is the text the transcription you meant to export? To leave out
marginalia, headings or other kinds of region, use `include_types` /
`exclude_types` ([Data formats](data.md#transcriptions-from-escriptorium-transkribus-or-htr-united)).
The split is made by page: 10% of pages for testing, 5% for watching training.

**5. Download the model** (login node), **then score it before training**:

```bash
python fetch.py config configs/letters.yaml
sbatch predict.slurm configs/letters.yaml --no-adapter
```

The end of the job's log (`logs/trl-predict-<jobid>.out`) shows the scores on your
test lines, for example `cer 0.53` for an untrained model. Every transcription is
in `predictions/letters__base__test.jsonl`.

**6. Train.** Estimate the time from your number of training lines:
lines × 3 epochs × 0.26 s. For 1,690 lines that's about 22 minutes, plus a few minutes
to load. Ask for about 1.5× the estimate:

```bash
sbatch --time=01:00:00 train.slurm configs/letters.yaml
```

Watch the log with `tail -f logs/trl-train-<jobid>.out`. The loss should fall
quickly in the first few hundred steps. The adapter is saved to `outputs/letters/final`.

**7. Score it again** on the same test lines:

```bash
sbatch predict.slurm configs/letters.yaml --adapter outputs/letters/final
```

Compare the two CERs. With ~1,700 lines, expect something like the medieval
manuscripts in [Usage](guidance/how-much-data.md): from about 0.5 untrained to
about 0.12. To find the lines where the model is still wrong, sort
`predictions/letters__letters__test.jsonl` by `cer`. If the result isn't good
enough, transcribe more pages (the curves keep improving to 10,000 lines), or
add related data from HTR-United or CHURRO-DS (Route C).

**8. Use it.** See [Use the fine-tuned model](using-models.md). A page-level model
transcribes a folder of page images with `--images`. A line-level model reads line
images, so new documents must first be segmented into lines, for example in
eScriptorium. Writing its transcriptions back into ALTO/PAGE for import into
eScriptorium is not supported yet.

### Route B: no transcriptions yet, start from CHURRO-DS

[CHURRO-DS](https://huggingface.co/datasets/stanford-oval/churro-dataset) has about
100,000 transcribed historical pages (research use only). Find the part that
matches your documents:

```bash
python find_data.py --language Spanish --from 1500 --to 1700 --type handwriting
```

It lists the matching collections, with their estimated dates, page counts and
licenses, and matching HTR-United datasets. See
[Data formats](data.md#find-more-training-data-churro-ds-and-htr-united) for all the options.

**First, try CHURRO-3B.** If CHURRO-DS covers your material, a model has already
been trained on it: [`stanford-oval/churro-3B`](https://huggingface.co/stanford-oval/churro-3B).
In our tests it read Spanish handwriting better than Qwen2.5-VL-3B fine-tuned on
1,000 CHURRO pages ([Usage](guidance/how-much-data.md)). Run it on a folder of
your page images:

```bash
python fetch.py config configs/churro3b_my_pages.yaml
sbatch predict.slurm configs/churro3b_my_pages.yaml --no-adapter --images data/my_page_images/
```

It writes a `.md` transcription next to each image. If those are good enough, you're
done. If not, correct its output for a few dozen of your own pages, so that you have
your own transcriptions, and go to Route A or C.

**To train your own model on CHURRO-DS instead**, for example a different or larger
base model, or a narrower period, write a config that downloads only the matching
files (here 7 of CHURRO's 107):

```bash
python find_data.py --language Spanish --from 1500 --to 1700 --type handwriting \
    --write-config configs/spanish_handwriting_1500_1700.yaml
python fetch.py config configs/spanish_handwriting_1500_1700.yaml
sbatch predict.slurm configs/spanish_handwriting_1500_1700.yaml --no-adapter
sbatch train.slurm   configs/spanish_handwriting_1500_1700.yaml
sbatch predict.slurm configs/spanish_handwriting_1500_1700.yaml --adapter outputs/spanish_handwriting_1500_1700/final
```

Here the test pages come from CHURRO-DS itself. That tells you how well the model
reads CHURRO's documents, not yours. Test on your own pages as soon as you have some (Route C).

### Route C: both, measured on your own pages

CHURRO-DS gives you hundreds or thousands of related pages. Your own pages teach
the model your hand and conventions, and they are the only fair test.
`configs/escriptorium_plus_churro.yaml` combines the two:

- **your export** (`data/my_export`, whole pages): 70% for training, 10% to watch
  training, and **20% for the test**;
- **1,000 random CHURRO pages** of Spanish handwriting, for training only.

CHURRO-DS has whole pages only, so this route works at `unit: page`.

```bash
cp configs/escriptorium_plus_churro.yaml configs/letters_churro.yaml
# edit: the xml source's path (data/letters), training.output_dir (outputs/letters_churro), and
# the CHURRO source: paste data_files and filters from
#   find_data.py --language <yours> --from <year> --to <year> --write-config ...
python data.py configs/letters_churro.yaml          # check: test pages must all be yours
python fetch.py config configs/letters_churro.yaml
```

Then three numbers, all on the same test pages:

```bash
sbatch predict.slurm configs/letters_churro.yaml --no-adapter                # 1. Qwen, untrained
sed 's|data/my_export|data/letters|' configs/churro3b_my_pages.yaml > configs/letters_churro3b.yaml
python fetch.py config configs/letters_churro3b.yaml
sbatch predict.slurm configs/letters_churro3b.yaml --no-adapter              # 2. CHURRO-3B, untrained
sbatch --time=04:00:00 train.slurm configs/letters_churro.yaml               #    ~2 h for 1,200 pages
sbatch predict.slurm configs/letters_churro.yaml --adapter outputs/letters_churro/final   # 3. trained
```

`letters_churro3b.yaml` uses the same split settings as `letters_churro.yaml`, so
its test pages are the same. Keep whichever model does best on your pages.
To see how much the CHURRO pages help, train once more with the CHURRO source
removed and compare.
