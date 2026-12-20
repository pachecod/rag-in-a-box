# CLAUDE.md

Notes for Claude Code. The README describes what the project does; this file says how a computer is set up to run it and how work moves between computers.

## The owner works on two computers

The repo on GitHub (`pachecod/rag-in-a-box`, branch `main`) is how work moves between them.

- **At the start of a session:** run `git pull` before changing anything.
- **When the owner says they're done, or asks to save or upload:** commit and push to `main`.
- Commit only when asked. Commits are by `pachecod <pachecod@gmail.com>`.

## Setting up a new computer

These steps match the first Mac's setup (macOS, Apple silicon, Homebrew). Skip any step that is already done.

1. **GitHub access.** The repo is private. Install the GitHub CLI (`brew install gh`), then have the owner run `gh auth login --hostname github.com --git-protocol https --web` in their own terminal. They must press Enter to open the browser and approve the one-time code there. Then clone with `gh repo clone pachecod/rag-in-a-box`.
2. **Git identity:** `git config --global user.name "pachecod"` and `git config --global user.email "pachecod@gmail.com"`. Also set `git config --global pull.rebase false`.
3. **Python environment.** Use Python 3.11 in `.venv`, built with uv (`brew install uv`). The README mentions a conda environment called `ist664`; it's not needed, and `.venv` takes its place.
   ```bash
   uv venv --python 3.11 .venv
   uv pip install --python .venv/bin/python jupyterlab ipykernel ipywidgets nltk numpy scikit-learn sentence-transformers anthropic pydantic nbstripout
   ```
   A uv environment has no `pip` inside it: install with `uv pip install --python .venv/bin/python ...`.
4. **NLTK data:**
   ```bash
   .venv/bin/python -c "import nltk; [nltk.download(p, quiet=True) for p in ['punkt','punkt_tab','stopwords','words','wordnet','omw-1.4','averaged_perceptron_tagger','averaged_perceptron_tagger_eng','maxent_ne_chunker','maxent_ne_chunker_tab']]"
   ```
5. **Jupyter kernel:** `.venv/bin/python -m ipykernel install --user --name ist664 --display-name "Python (ist664)"`
6. **Keep `.venv` out of git** without changing `.gitignore`: `echo ".venv/" >> .git/info/exclude`
7. **Strip notebook outputs on commit:** `.venv/bin/nbstripout --install`. This setting is stored in `.git/config`, so every clone needs it. Without it, saved outputs in `newsrag.ipynb` cause merge conflicts between the two computers.
8. **The NewsHouse corpus.** `data/corpus/newshouse.jsonl` (3,638 articles, about 17 MB) is deliberately not in git. The owner copies it from the other computer by hand. Without it, the notebook runs on the 1925 stories only. `fetch_news.ipynb` can download it again, which takes about an hour.
9. **Local language model:** `brew install ollama`, then `brew services start ollama` (it starts at login), then `ollama pull llama3.1:8b` (4.9 GB). The web page finds Ollama at `http://127.0.0.1:11434` and picks `llama3.1:8b` by default.

10. **Cloudflare hosted version (optional, only to publish the site):** `brew install node`, then from `cloudflare/` run `npm install` and have the owner run `npx wrangler login` in their own terminal (it opens the browser). The build and deploy steps are in `cloudflare/README.md`. The built site, `cloudflare/dist/`, holds The NewsHouse articles and is never committed, so each computer builds it with `python cloudflare/build.py`.

## Running it

```bash
.venv/bin/jupyter lab newsrag.ipynb
```

Use the **Python (ist664)** kernel and choose **Run → Run All Cells**. The last cell serves the search page at `http://127.0.0.1:8664/`.

- **First run on a new computer:** it downloads the embedding model and embeds The NewsHouse, which takes about 4 minutes. The results are saved in `data/cache/`, which isn't in git.
- **Running headless:** to test the notebook while the owner's Jupyter kernel holds port 8664, run a copy with `WEB_PORT` changed, from the repo folder (the notebook reads data relative to the current folder), with `--ExecutePreprocessor.kernel_name=ist664`. Set `NEWSRAG_NO_BROWSER=1` so no browser window opens.
