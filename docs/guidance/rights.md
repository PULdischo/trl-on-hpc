---
use_cases: [N5]
---

# Rights, privacy and publishing

Historical material often comes with conditions. Scans may be under restricted access, a
donor or archive agreement may limit their use, testimony may contain personal
information, and your transcriptions may be under embargo until your dissertation or
edition appears. This page explains where your data goes at each step, and how to keep it
where it is allowed to be.

On this page, you will learn:

- which steps keep your data on the cluster and which send it elsewhere,
- how to stop restricted data from being sent to an API by mistake,
- what a trained model can reveal about its training data,
- what to check before you publish transcriptions or a model.

This page is practical guidance, not legal advice. Your archive's terms, your IRB protocol
and Princeton's policies take precedence. When in doubt, ask before you send or publish
anything.

## Where your data goes

| Step | Where your images and text go |
|---|---|
| Training and prediction (`train.slurm`, `predict.slurm`) | Nowhere: they run on the cluster, with open-weight models stored on the cluster. Jobs run offline, so they cannot download or upload anything. |
| Downloads (`fetch.py`) | Only downloads, except `fetch.py to-hub`, which uploads a model to Hugging Face |
| Frontier models (`api_predict.py`) | **Sent outside**: each image goes to the model provider through the Princeton AI Sandbox, an enterprise account |
| Publishing a model (`fetch.py to-hub`) | The adapter, its model card and its training records go to Hugging Face, private unless you add `--public` |

The AI Sandbox is Princeton's enterprise account, so sending openly licensed or research
datasets to it for a research comparison is usually fine; we scored CHURRO-DS pages this
way. What needs checking is your own material's terms: an archive or donor agreement, an
embargo, or personal data under an IRB protocol may not allow any outside service, even an
enterprise one. For such material, fine-tuning an open model keeps everything on the
cluster, and scoring frontier models is optional.

## Keep restricted data on the cluster

**Limit who can read it.** Files on scratch can be readable by other users, depending on
how the folder was created. Make your data folder readable by you only:

```bash
chmod -R go-rwx /scratch/gpfs/<PI>/<YourFolder>/trl-on-hpc/data/<collection>
```

Replace `<YourNetID>` with your NetID and `<collection>` with the folder name. For a
project shared with a group, ask your research computing contact for a group folder
instead.

**Keep it out of Git.** The repository's `.gitignore` already leaves out `data/`,
`outputs/`, `predictions/` and `logs/`. Keep your data in those folders, and don't
`git add -f` anything from them.

**Remember that scratch is not backed up.** Keep your original scans and transcriptions
somewhere that is, such as your department's or project's backed-up storage.

## Stop data from being sent to an API

`api_predict.py` refuses to send data that is marked as not allowed to leave the cluster,
and it checks every config before it sends anything. There are two ways to mark data:

- **A `NO_API` file in the data folder.** Create an empty file named `NO_API` in the
  folder; it protects every config that reads from that folder or any folder inside it.
  This is the safest choice, because it stays with the data:

    ```bash
    touch data/<collection>/NO_API
    ```

- **`api_allowed: false` in a config**, for one config at a time.

If you have checked that you may send a dataset marked with `NO_API` to the provider,
`api_allowed: true` in the config lifts the block. When a config is blocked, you see:

```text
Not sending configs/letters.yaml to an API: data/letters/NO_API marks this data as not for outside APIs.
```

## What a trained model can reveal

A fine-tuned model can repeat passages from its training text, especially rare names and
phrases it saw several times. If your transcriptions are confidential or under embargo,
treat the adapter trained on them the same way.

The adapter folder also records its training data (see
[What is saved with the adapter](../using-models.md#what-is-saved-with-the-adapter)):

- `training_data.json` and the model card list every data source with its license.
- `training_data.jsonl` lists every training and test example by file name or ID.

These hold references, never images or text. But file names can be revealing, for
example when they contain a person's name or a case number. Check them before you share
the adapter.

## Check licenses before you publish

**The data you trained on.** Licenses differ, and a published model carries the
obligations of its training data:

- CHURRO-DS is for research use only. Don't publish a model trained on it, or its
  transcriptions, for other uses.
- HTR-United datasets each have their own license, often CC BY (credit the authors), but
  some are non-commercial (CC BY-NC).
- The license of a dataset's transcriptions and the rights in its images can differ. Some
  datasets license the transcriptions openly while the library keeps the rights in the
  images. Check both.

The model card that `fetch.py to-hub` uploads lists each source with its license, so the
credit goes with the model.

**The model you started from.** Open-weight models have their own licenses. Check the
base model's page on Hugging Face before you publish an adapter or a merged model.

**Your transcriptions.** If your archive allows it, publishing your transcriptions with
their images, for example on Zenodo and listed in [HTR-United](https://htr-united.github.io),
helps the next project that works on similar material.

## Summary

- Training and prediction keep everything on the cluster; only `api_predict.py` and
  `fetch.py to-hub` send anything out.
- Mark restricted data with a `NO_API` file, so it can't be sent to an API by mistake.
- Treat a model trained on confidential text as confidential.
- Check the licenses of your training data, your images and the base model before you
  publish.

Next, read [Which model?](choosing-a-model.md) to compare open models with frontier
models on material you may send, or [Use the fine-tuned model](../using-models.md) to
share an adapter.
