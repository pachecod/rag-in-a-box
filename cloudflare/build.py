"""Build the Cloudflare version of the web page into cloudflare/dist/.

Runs newsrag.ipynb the same way the local app does (its processing cells load saved results),
then writes everything the page needs as files, so the search can run in the visitor's browser:

  dist/index.html            web/index.html, plus a <script> that answers the page's /api/... requests
  dist/hosted.js             that script: the same search as the notebook, in JavaScript
  dist/icons/                the app icons
  dist/data/site.json        sources, test questions, overview and search settings
  dist/data/<source>/articles.json   every article, as the page shows it
  dist/data/<source>/index.json      the keyword index (BM25 and TF-IDF share it)
  dist/data/<source>/entities.json   people, organizations and places for each article
  dist/data/<source>/vectors.bin     passage embeddings for the dense search (16-bit floats)

dist/ holds The NewsHouse articles, so it is not in git. Run from the repo folder:

    python cloudflare/build.py

The names (named-entity tagging) take a few minutes the first time; they are saved in
data/cache/ and reused.
"""
import contextlib
import io
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from IPython.core.interactiveshell import InteractiveShell

REPO = Path(__file__).resolve().parent.parent
HERE = REPO / "cloudflare"
DIST = HERE / "dist"
os.chdir(REPO)  # the notebook reads its data relative to the repo folder
os.environ["NEWSRAG_NO_BROWSER"] = "1"
shell = InteractiveShell.instance()
ns = shell.user_ns


def run_notebook() -> None:
    """Run the notebook's code cells, except the line that starts its web server."""
    start = time.time()
    cells = json.load(open(REPO / "newsrag.ipynb", encoding="utf-8"))["cells"]
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if "WEB_URL = start_web()" in src:
            src = src.split("WEB_URL = start_web()")[0]
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            result = shell.run_cell(src)
        if not result.success:
            print(out.getvalue()[-4000:])
            sys.exit(f"Notebook cell {i} failed.")
    print(f"Notebook loaded ({time.time() - start:.0f}s).", flush=True)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  {path.relative_to(DIST)}  {path.stat().st_size / 1e6:.1f} MB", flush=True)


def _entities(job):
    source, doc_id = job
    return doc_id, ns["article_entities"](source, doc_id)


ns["_entities"] = _entities  # IPython's namespace is __main__ now: the workers find the function there


def all_entities(source: str, ids) -> dict:
    """article_entities for every article, saved in data/cache/ because it is slow."""
    cache = REPO / "data" / "cache" / f"entities_{source}.json"
    saved = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    todo = [i for i in ids if i not in saved]
    if todo:
        print(f"  finding names in {len(todo)} articles...", flush=True)
        with mp.get_context("fork").Pool() as pool:  # forked workers share the loaded notebook
            for n, (doc_id, ents) in enumerate(pool.imap_unordered(_entities, [(source, i) for i in todo], chunksize=8), 1):
                saved[doc_id] = ents
                if n % 500 == 0:
                    print(f"    {n}/{len(todo)}", flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    return {i: saved[i] for i in ids}


def export_source(source: str) -> dict:
    s = ns["SEARCH"][source]
    r = s["retrievers"]
    ids = list(s["by_id"])
    pos = {doc_id: n for n, doc_id in enumerate(ids)}
    out = DIST / "data" / source

    rows = []
    for doc_id in ids:
        row = ns["article_row"](source, doc_id, 0)
        for key in ("rank", "score", "gold"):
            del row[key]
        rows.append(row)
    write_json(out / "articles.json", rows)

    # One index for both keyword retrievers: they use the same preprocessing.
    bm25, tfidf = r["bm25"], r["tfidf"]
    assert bm25.pre == tfidf.pre, "BM25 and TF-IDF use different preprocessing"
    terms = {t: [x for doc_id, tf in post for x in (pos[doc_id], tf)] for t, post in bm25.index.items()}
    norms = [0.0] * len(ids)
    for t, post in bm25.index.items():
        idf = tfidf.idf[t]
        for doc_id, tf in post:
            norms[pos[doc_id]] += ((1 + np.log(tf)) * idf) ** 2
    write_json(out / "index.json", {
        "doc_len": [bm25.doc_len[i] for i in ids],
        "tfidf_norm": [float(np.sqrt(n)) or 1.0 for n in norms],
        "terms": terms})

    # Dense search: each passage's vector as 16-bit floats (half the size, and the rankings barely
    # change; 8-bit changed them noticeably), after the number of passages, the dimension and each
    # passage's article. Cloudflare Pages takes files up to 25 MiB.
    dense = r["dense"]
    v = np.asarray(dense.vectors, dtype=np.float16)
    owner = np.array([pos[d] for d in dense.owner], dtype=np.uint32)
    header = np.array([len(v), v.shape[1]], dtype=np.uint32)
    (out / "vectors.bin").write_bytes(header.tobytes() + owner.tobytes() + v.tobytes())
    assert (out / "vectors.bin").stat().st_size < 25 * 2**20, "vectors.bin is over Cloudflare's 25 MiB limit"
    print(f"  {(out / 'vectors.bin').relative_to(DIST)}  {(out / 'vectors.bin').stat().st_size / 1e6:.1f} MB "
          f"({len(v)} passages)", flush=True)

    write_json(out / "entities.json", all_entities(source, ids))
    return {"questions": s["questions"], "ids": ids}


def main() -> None:
    run_notebook()
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir()
    cfg = ns["CONFIG"]
    site = {"sources": {}, "questions": {}, "overview": ns["OVERVIEW"],
            "settings": {"bm25": cfg["retrieval"]["bm25"], "hybrid": cfg["retrieval"]["hybrid"],
                         "dense_model": cfg["retrieval"]["dense"]["model"],
                         "time_aware": cfg["time_aware"], "rank_depth": ns["RANK_DEPTH"]}}
    for source in ns["SEARCH"]:
        print(f"{source}:", flush=True)
        site["sources"][source] = ns["source_info"](source)
        site["questions"][source] = export_source(source)["questions"]
    write_json(DIST / "data" / "site.json", site)

    # The page: web/index.html with hosted.js loaded first.
    page = (REPO / "web" / "index.html").read_text(encoding="utf-8")
    assert page.count("\n<script>") == 1
    page = page.replace("\n<script>", '\n<script src="hosted.js"></script>\n<script>', 1)
    (DIST / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(HERE / "hosted.js", DIST / "hosted.js")
    shutil.copytree(REPO / "icons", DIST / "icons")
    total = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file())
    print(f"Built {DIST.relative_to(REPO)}/ ({total / 1e6:.0f} MB). Deploy it with: cd cloudflare && npx wrangler pages deploy")


if __name__ == "__main__":
    main()
