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
