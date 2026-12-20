# RAG in a Box on Cloudflare (test version)

A copy of the web page that runs on Cloudflare Pages, free, behind a password, with no Python
server. The local app (`newsrag.ipynb` and `web/index.html`) is unchanged and is still the
source of truth: this folder builds the hosted copy from it.

## How it works

- **Search runs in the visitor's browser.** `build.py` runs the notebook and exports its data
  to `dist/`. `hosted.js` then answers the page's `/api/...` requests in the browser with the
  same search as the notebook. It covers BM25, TF-IDF, dense (the same all-MiniLM-L6-v2 model,
  run by Transformers.js), hybrid, time-aware ranking and the filters. On all 47 test
  questions, with each retriever and time-aware ranking on and off, 378 of 379 searches return
  the notebook's exact top 10. The other one has the same ten articles with two near-ties
  swapped.
- **The language model runs on Cloudflare Workers AI**, through `functions/api/chat.js`.
  Llama 4 Scout is the default; Llama 3.3 70B and Gemma 4 are also in the list. Llama 3.1 8B,
  the local app's model, was retired from Workers AI on 2026-05-30. The models are free up to
  Workers AI's daily allowance, and visitors install nothing.
- **A password protects everything**: the page, the data files and the model.
  `functions/_middleware.js` checks it. Any user name works.
- **First visit:** the browser downloads the archive, about 55 MB, and on the first dense or
  hybrid search the model, about 90 MB. The browser keeps both, so later visits are quick.

`dist/` contains The NewsHouse articles, so it is never committed (see `.gitignore`).

## Build and deploy

From the repo folder, with the notebook's Python environment:

```bash
python cloudflare/build.py          # writes cloudflare/dist/ (the names take a few minutes the first time)
cd cloudflare
npm install                         # first time on a computer: installs wrangler
npx wrangler login                  # first time: approve in the browser
npx wrangler pages deploy           # the first deploy creates the project "rag-in-a-box"
npx wrangler pages secret put SITE_PASSWORD   # first time: choose the password
```

The site is at `https://rag-in-a-box.pages.dev`. After changing the notebook or
`web/index.html`, run `build.py` again, then deploy again.

## Limits to know

- Workers AI's free allowance is 10,000 "neurons" a day, shared by the whole account. That's
  enough for a test or a class demo, not for heavy use. When it runs out, the model answers with
  an error until the next day; search keeps working.
- Workers AI retires models from time to time. When a model is retired, its answers fail with
  an error that names it. Pick a replacement from `npx wrangler ai models list`, then change it
  in `hosted.js` and `functions/api/chat.js`, rebuild and deploy.
- Cloudflare Pages takes files up to 25 MiB. The NewsHouse passage vectors are 24.2 MiB, and
  `build.py` stops with an error if a corpus outgrows the limit.
