# Editing these docs

This site is built from the Markdown files in [`docs/`](https://github.com/PULdischo/trl-on-hpc/tree/main/docs)
with [Zensical](https://zensical.org), using the settings in `mkdocs.yml` (the Material for MkDocs
format). Every push to `main` that changes `docs/` or `mkdocs.yml` rebuilds and publishes it
with GitHub Actions (`.github/workflows/docs.yml`). Each page has an edit button that opens
the file on GitHub.

To preview your changes before pushing, on a login or vis node:

```bash
uv venv --python 3.12 ~/.venvs/docs                # once; or anywhere on scratch
VIRTUAL_ENV=~/.venvs/docs uv pip install -r docs/requirements.txt
~/.venvs/docs/bin/zensical build --strict          # fails on broken links; writes site/
```

To browse it, run `~/.venvs/docs/bin/zensical serve` on the cluster and forward the port
from your computer: `ssh -L 8000:localhost:8000 <YourNetID>@della-vis2.princeton.edu`,
then open <http://localhost:8000>.

Link to another page with a relative path to its `.md` file (`[walkthrough](../walkthrough.md)`),
and to code in the repository with a full GitHub link.

## Use cases

`docs/use-cases.yml` lists the kinds of project these docs are for. Each page names the use
cases it covers at its top:

```yaml
---
use_cases: [M2, N3]
---
```

`python scripts/check_use_cases.py` fails if a use case has no guide page, or, for a kind of
material, no case study, unless its status is `planned`. It also rewrites
[Find your use case](../use-cases.md), so run it after changing either. The docs build runs it
with `--check`.

## Writing style

These pages follow a few rules adapted from the
[DigitalOcean style guide](https://docs.digitalocean.com/style/pdocs/) and from how
[Real Python](https://realpython.com) structures its tutorials. They exist so that a
researcher who is new to the cluster, or to machine learning, can follow a page without
asking someone.

**Open every page with what the reader gets.**

- How-to pages start with one or two sentences on what you will do, then a short list:
  "In this guide, you will: …". Give the time it takes when you know it.
- Case studies start with the question and a short answer, then the details.
- Put what the reader needs first in a **Prerequisites** list near the top, each item
  linked to the page that covers it.

**Write steps the reader can follow without guessing.**

- Number steps when their order matters, and phrase step headings as actions:
  "Request a GPU", not "Requesting a GPU".
- Before each code block, say what it does and where to run it (login node, vis node,
  or a Slurm job). After it, say what you should see. Show expected output in its own
  block, labelled as output.
- Give every code block a language (`bash`, `yaml`, `python`, `text`). Leave out shell
  prompts (`$`) so commands can be copied.
- Write placeholders as `<YourNetID>`, `<jobid>`, `<config.yaml>`, and say what goes there
  the first time one appears.
- Put file names, paths, options, config keys and commands in `code`.

**Explain why, not only how.**

- Give the reason for a setting or a step in a sentence, especially when it is not the
  obvious choice ("Work in scratch, because your home folder is too small for models").
- Define a term the first time a page uses it: CER, LoRA, adapter, epoch, MIG slice.
- Report numbers with what they mean: "CER 0.10 (one character in ten wrong)" and
  "lower is better" on the first table of a page.
- State versions and dates for anything that changes: models, prices, library versions.

**Mark what can cost time.**

- Use a note box for side information and a warning box for things that waste hours
  or GPU time:

```text
/// note
Prefer uv? ...
///

/// warning | Don't run GPU work on login or vis nodes
...
///
```

**End with what to take away and where to go next.**

- Finish longer pages with a few bullet points that sum up the page and links to the
  next pages to read.

**Keep the language plain.**

- Address the reader as "you"; use "we" for what we did in our experiments.
- Prefer short sentences and common words. Avoid idioms, and avoid "just", "simply",
  "easy" and "obviously": what is easy for one reader is not for another.
- Use link text that says where the link goes, not "here".
- Use American spelling (modernize, specialized, neighboring).
