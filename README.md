# newsrag: RAG in a Box for Newsrooms (version 0.7)

The retrieval half of the final project described in `../proposal3.md`.

## What this version does

- Streams a fixed slice of the 1925 [American Stories](https://huggingface.co/datasets/dell-research-harvard/AmericanStories) newspaper data and keeps articles on three topics: the Floyd Collins cave rescue, the Scopes trial and the Shenandoah airship crash.
- Converts each article into one standard record: headline, byline, date, newspaper, URL and body.
- Merges reprints of the same wire story (word-set containment of 0.7 or more).
- Indexes the 81 chosen articles with four kinds of retriever:
  - TF-IDF (cosine) and BM25, written from scratch on NLTK tokens
  - Dense: a local sentence-transformers model (`all-MiniLM-L6-v2`) over 120-word overlapping passages; an article scores as its best passage
  - Hybrid: a keyword retriever and the dense retriever fused with reciprocal rank fusion
- Scores 34 settings (each retriever with every preprocessing combination that applies to it) on 20 answerable test questions using P@k, R@k and MRR.

- Imports The NewsHouse (thenewshouse.com) as a second corpus with `fetch_news.ipynb`, and scores and searches both sources in one run.

- Can answer with a language model on the web page: the notebook finds the articles, and the model answers from them with numbered citations, or says "Not in the corpus."

Not built yet: query expansion, scored generation (the LLM judge) and guardrails beyond the answer-only-from-excerpts instruction.

## Run it

The project is two notebooks. Open each in Jupyter with the **Python (ist664)** kernel (the `ist664` conda environment: Python 3.11 with NLTK and its data, sentence-transformers, the Anthropic SDK and pydantic) and choose **Run → Run All Cells**.

**Data in this repository:** the 1925 American Stories data is included. The NewsHouse stories are not: run `fetch_news.ipynb` to download them into `data/corpus/` and `data/raw/` (about an hour). Until then, `newsrag.ipynb` skips The NewsHouse and works on the 1925 stories only. The saved embeddings in `data/cache/` aren't included either; the notebook rebuilds them on its first run.

### `fetch_news.ipynb`: import stories from a news website

Downloads every story from a WordPress news site, set up for [The NewsHouse](https://thenewshouse.com). We have permission to use its full text for this project.
- **How it gets the text:** the site's RSS feed has only summaries, so the notebook reads the site's WordPress data API. Older posts keep their text outside the API, so for those it reads the story's web page and keeps only the story paragraphs.
- **Speed:** it pauses one second between requests, so the first full download takes about an hour.
- **Reruns:** it can be stopped and rerun. It continues where it left off and later fetches only new posts.
- **Output:** `data/corpus/newshouse.jsonl`, in the same article format as the 1925 corpus.

To use another WordPress site, change `site`, `name` and the class-name settings in its settings cell.

### `newsrag.ipynb`: the NLP analysis

Run All does everything, on both sources:
- **Build:** builds the 1925 American Stories corpus. The first run streams 20,000 pages, which takes about 2 minutes; later runs reuse the saved data unless `REFETCH = True` in section 7.
- **Check:** checks that the NewsHouse corpus from `fetch_news.ipynb` is present. A missing source is skipped.
- **Score:** scores every retriever on each source's test questions: 34 settings for the 1925 papers and 17 for The NewsHouse. It then prints a side-by-side comparison of the two sources, which is the transfer experiment.
- **Index:** builds the search retrievers for both sources.
- **Time-aware questions:** reads dates and "latest"-type words in questions, and moves articles from that time to the front. It is scored with this ranking off and on (`results/time_aware.csv`).
- **Section classifier:** predicts a NewsHouse story's category from its text, comparing Naive Bayes, logistic regression and a linear SVM with 5-fold cross-validation (`results/section_classifier.json`).
- **Named entities:** finds the people, organizations and places in a story with NLTK, and compares the two sources on a sample of articles.
- **Source overview:** size, dates, categories, tags, OCR noise and the most distinctive words of each source.

At the end, it starts a search service and opens the **web page** at `http://127.0.0.1:8664/` for searching, chatting with a language model about the results, and browsing every analysis on its Overview tab. You can minimize the notebook and test there. The page is its own file, `web/index.html`; the notebook only serves it and answers its searches, and it reads the file fresh on every load, so page edits need no rerun.
- **Choosing a question:** pick a source, then pick a test question from the list or type your own. You can narrow the search by category, tag or year, and turn time-aware ranking on or off.
- **Reading articles:** click a headline to read the article, with its category, the classifier's guess, its tags and its named entities. Click any of these to search with it.
- **Checking test questions:** for a test question, the page shows the reference answer and marks the correct articles ✓.
- **Answering with a language model:** on the Search tab, choose "Answer with a language model, as a chat" instead of "Show the matching articles". The model answers from the articles the search finds and cites them as [1], [2] and so on; click a citation to open the article. The page calls the model itself, not the notebook. It lists every model on the local servers it knows (Ollama, LM Studio, llama.cpp), which run on this computer, plus Claude, which runs in Anthropic's cloud and needs an API key typed into the page. To change models, servers, the number of articles or the instructions, edit `CHAT_SETTINGS` and `SYSTEM_PROMPT` at the top of the script in `web/index.html`. Llama 3.1 8B is installed through Ollama (ollama.com); add others with, for example, `ollama pull llama3.2:3b`.

The page runs as long as the notebook's kernel does. Sections 11 and 12 offer the same form inside the notebook.

Other details:
- **Run time:** a full run takes under a minute once the data is present. The first run also downloads the 90 MB embedding model and embeds The NewsHouse, which takes about 4 minutes. The embeddings are saved in `data/cache/` and reused; delete that folder to force them to be recomputed.
- **Settings:** all are in the `CONFIG` cell in section 1, including the list of sources.
- **Self-checks:** section 6 runs 16 tests and stops the notebook if any fails.
- **Determinism:** every step of the analysis is deterministic, so rerunning produces identical files.

### `reader.html`: browse a corpus

Open it in a browser and choose a file from `data/corpus/` to read the articles: a headline list with search, and the full text of the selected story.

### `cloudflare/`: the hosted version

A copy of the web page that runs on Cloudflare Pages behind a password, with search in the visitor's browser and the language model on Cloudflare Workers AI. `cloudflare/README.md` explains how it works and how to build and deploy it. Publishing happens from a computer with `npx wrangler pages deploy`; pushing to GitHub does not update the live site.

## Files

| Path | What it is |
|---|---|
| `fetch_news.ipynb` | Downloads stories from a news website into `data/corpus/` |
| `newsrag.ipynb` | All the analysis code, tests and settings |
| `web/index.html` | The web page: Search and Overview tabs, and the language model settings |
| `icons/` | The app icons the page shows |
| `reader.html` | A simple browser reader for the corpus files |
| `cloudflare/` | The hosted Cloudflare Pages version and its build and deploy steps (see `cloudflare/README.md`) |
| `data/raw/american_stories_1925_candidates.jsonl` | On-topic 1925 articles saved by the analysis notebook's fetch step |
| `data/raw/newshouse_posts.jsonl`, `newshouse_site.json` | Every downloaded NewsHouse post as extracted, plus the site's name, category names and tag names |
| `data/corpus/<source>.jsonl` | One corpus per file, one article per line: `american_stories_1925` (81 articles) and `newshouse` (3,638) |
| `data/questions/<source>.jsonl` | Test questions, each with gold article ids and a reference answer |
| `data/cache/embeddings/` | Saved passage embeddings (safe to delete) |
| `results/retrieval_dev_<source>.csv` | Scores for every retriever and preprocessing setting |
| `results/retrieval_dev_<source>_log.jsonl` | Every question's ranked results for every setting |
| `results/time_aware.csv` | Each search retriever's scores with time-aware ranking off and on |
| `results/section_classifier.json` | Section classifier scores: each model, each category and the most common mistakes |

## Test questions

All test questions are marked `"status": "draft"`. Claude wrote them and checked each answer against the article text, including searching every article for each answer so that the gold set lists every article that contains it. They still need a human review before results are reported.

- **1925 American Stories:** 23 questions (20 answerable, 3 unanswerable).
- **The NewsHouse:** 24 questions (20 answerable, 4 unanswerable), spread across topics and years from 2018 to 2026.
  - Some have several correct articles, such as the March 2026 hiring of Gerry McNamara (8 articles) and Sean Tucker's five touchdowns (2).
  - The unanswerable ones were checked to have no answer anywhere in the corpus.
