// RAG in a Box, Cloudflare version: answers the page's /api/... requests in the browser.
//
// The local app's page asks the notebook's Python server for search results, article lists and
// names. This site has no Python server, so this script, loaded before the page's own script,
// answers those requests itself from files that cloudflare/build.py exported from the notebook.
// The search follows the notebook's code (sections 4 and 5) step by step:
//   - BM25 and TF-IDF on the notebook's own index; queries are tokenized like NLTK's word_tokenize.
//   - Dense: the same all-MiniLM-L6-v2 model, run in the browser by Transformers.js, against the
//     notebook's passage vectors.
//   - Hybrid (TF-IDF + dense, reciprocal rank fusion), time-aware ranking and the filters.
// Only /api/chat goes to the site's server (a Cloudflare function that runs Llama on Workers AI).
(() => {
  const realFetch = window.fetch.bind(window);
  const DATA = "data/";
  const loaded = {};
  const once = (key, make) => (loaded[key] ??= make().catch((e) => { delete loaded[key]; throw e; }));

  // A small note in the corner while the archive downloads (the first search only).
  let noteEl = null;
  function note(text) {
    if (!noteEl) {
      noteEl = document.createElement("div");
      noteEl.style.cssText = "position:fixed;left:16px;bottom:16px;z-index:30;background:#222;color:#fff;" +
        "padding:8px 12px;border-radius:6px;font:13px system-ui,sans-serif;opacity:.92;max-width:420px";
      document.body.append(noteEl);
    }
    noteEl.textContent = text;
    noteEl.hidden = !text;
  }
  async function download(path, label, as = "json") {
    note(`Downloading ${label} (first time only)...`);
    try {
      const r = await realFetch(DATA + path);
      if (!r.ok) throw new Error(`Couldn't download ${path} (${r.status}).`);
      return as === "json" ? await r.json() : await r.arrayBuffer();
    } finally { note(""); }
  }

  const site = () => once("site", () => download("site.json", "the archive list"));
  const label = async (source) => (await site()).sources[source].label;

  async function articles(source) {
    return once("articles:" + source, async () => {
      const rows = await download(`${source}/articles.json`, `${await label(source)} articles`);
      const byId = new Map(rows.map((a, i) => [a.id, a]));
      return { rows, byId, ids: rows.map((a) => a.id) };
    });
  }

  // ------------------------------------------------------------ tokenizing (notebook section 2)
  // clean_scan_text: undo the line layout of a scanned newspaper column.
  function cleanScanText(text) {
    text = text.replace(/(\w)-[ \t]*\n[ \t]*(\w)/g, "$1$2")
      .replace(/\n{3,}/g, "\n\n").replace(/(?<!\n)\n(?!\n)/g, " ").replace(/[ \t]+/g, " ");
    return text.split("\n\n").map((p) => p.trim()).filter(Boolean).join("\n\n");
  }
  // NLTK's NLTKWordTokenizer (word_tokenize without the sentence splitter: the edge-punctuation
  // step below removes the only thing sentence splitting changes, a sentence's final period).
  const NLTK = [
    // STARTING_QUOTES
    [/([«“‘„]|[`]+)/g, " $1 "], [/^"/g, "``"], [/(``)/g, " $1 "], [/([ ([{<])("|'{2})/g, "$1 `` "],
    [/(?<!\w)(')(?!(?:re|ve|ll|m|t|s|d|n)\b)(?=\w)/gi, "$1 "],
    // PUNCTUATION
    [/([^.])(\.)([\])}>"'»”’ ]*)\s*$/g, "$1 $2 $3 "], [/([:,])([^\d])/g, " $1 $2"], [/([:,])$/g, " $1 "],
    [/\.{2,}/g, " $& "], [/[;@#$%&]/g, " $& "], [/[‒-―]/g, " $& "],
    [/([^.])(\.)([\])}>"']*)\s*$/g, "$1 $2$3 "], [/[?!]/g, " $& "], [/([^'])' /g, "$1 ' "], [/[*]/g, " $& "],
    // PARENS_BRACKETS, DOUBLE_DASHES
    [/[\][(){}<>]/g, " $& "], [/--/g, " -- "],
  ];
  const NLTK_END = [
    // ENDING_QUOTES (after padding the text with spaces)
    [/([»”’])/g, " $1 "], [/''/g, " '' "], [/"/g, " '' "], [/\s+/g, " "],
    [/([^' ])('[sS]|'[mM]|'[dD]|') /g, "$1 $2 "], [/([^' ])('ll|'LL|'re|'RE|'ve|'VE|n't|N'T) /g, "$1 $2 "],
    // CONTRACTIONS2 and CONTRACTIONS3
    [/\b(can)(not)\b/gi, " $1 $2 "], [/\b(d)('ye)\b/gi, " $1 $2 "], [/\b(gim)(me)\b/gi, " $1 $2 "],
    [/\b(gon)(na)\b/gi, " $1 $2 "], [/\b(got)(ta)\b/gi, " $1 $2 "], [/\b(lem)(me)\b/gi, " $1 $2 "],
    [/\b(more)('n)\b/gi, " $1 $2 "], [/\b(wan)(na)(?=\s)/gi, " $1 $2 "],
    [/ ('t)(is)\b/gi, " $1 $2 "], [/ ('t)(was)\b/gi, " $1 $2 "],
  ];
  function wordTokenize(text) {
    for (const [re, sub] of NLTK) text = text.replace(re, sub);
    text = " " + text + " ";
    for (const [re, sub] of NLTK_END) text = text.replace(re, sub);
    return text.split(/\s+/).filter(Boolean);
  }
  // Preprocess(scan_cleanup=True), no stopword removal or stemming: the search settings.
  function tokens(text) {
    const out = [];
    for (let tok of wordTokenize(cleanScanText(text).toLowerCase())) {
      tok = tok.replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, "");
      if (tok && /[a-z0-9]/.test(tok)) out.push(tok);
    }
    return out;
  }

  // ------------------------------------------------------------ retrievers (notebook section 4)
  // Ties break on article id, as in the notebook's _rank.
  const rank = (scores, k) => [...scores].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)).slice(0, k);

  async function keywordIndex(source) {
    return once("index:" + source, async () => {
      const [ix, arts] = [await download(`${source}/index.json`, `the ${await label(source)} search index`), await articles(source)];
      const n = ix.doc_len.length;
      ix.n = n;
      ix.avg = ix.doc_len.reduce((a, b) => a + b, 0) / n;
      ix.ids = arts.ids;
      return ix;
    });
  }
  async function bm25(source, query, k) {
    const ix = await keywordIndex(source), { k1, b } = (await site()).settings.bm25;
    const scores = new Map();
    for (const t of tokens(query)) {
      const post = ix.terms[t];
      if (!post) continue;
      const df = post.length / 2, idf = Math.log(1 + (ix.n - df + 0.5) / (df + 0.5));
      for (let i = 0; i < post.length; i += 2) {
        const d = post[i], tf = post[i + 1];
        const norm = 1 - b + b * ix.doc_len[d] / ix.avg;
        scores.set(d, (scores.get(d) || 0) + idf * tf * (k1 + 1) / (tf + k1 * norm));
      }
    }
    return rank([...scores].map(([d, s]) => [ix.ids[d], s]), k);
  }
  async function tfidf(source, query, k) {
    const ix = await keywordIndex(source);
    const idf = (t) => Math.log((1 + ix.n) / (1 + ix.terms[t].length / 2)) + 1;
    const counts = new Map();
    for (const t of tokens(query)) if (ix.terms[t]) counts.set(t, (counts.get(t) || 0) + 1);
    const qw = [...counts].map(([t, c]) => [t, (1 + Math.log(c)) * idf(t)]);
    const qnorm = Math.sqrt(qw.reduce((a, [, w]) => a + w * w, 0)) || 1;
    const scores = new Map();
    for (const [t, w] of qw) {
      const post = ix.terms[t], it = idf(t);
      for (let i = 0; i < post.length; i += 2) {
        const d = post[i], dw = (1 + Math.log(post[i + 1])) * it / ix.tfidf_norm[d];
        scores.set(d, (scores.get(d) || 0) + (w / qnorm) * dw);
      }
    }
    return rank([...scores].map(([d, s]) => [ix.ids[d], s]), k);
  }

  // Dense: the sentence-embedding model runs in the browser (downloaded once, then cached by it).
  let embedder = null;
  async function embed(text) {
    embedder ??= (async () => {
      note("Downloading the search model (about 90 MB, first time only)...");
      try {
        const { pipeline } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3");
        const model = (await site()).settings.dense_model.replace("sentence-transformers/", "Xenova/");
        // Full precision: the smaller 8-bit model ranks noticeably differently from the notebook's.
        return await pipeline("feature-extraction", model, { dtype: "fp32" });
      } catch (e) { embedder = null; throw new Error("Couldn't load the dense search model: " + e.message); }
      finally { note(""); }
    })();
    const out = await (await embedder)(text, { pooling: "mean", normalize: true });
    return out.data;
  }
  async function vectors(source) {
    return once("vectors:" + source, async () => {
      const buf = await download(`${source}/vectors.bin`, `the ${await label(source)} passage vectors`, "bin");
      const [n, dim] = new Uint32Array(buf, 0, 2);
      return { n, dim, owner: new Uint32Array(buf, 8, n), v: halfToFloat(new Uint16Array(buf, 8 + 4 * n, n * dim)),
               ids: (await articles(source)).ids };
    });
  }
  // 16-bit floats (as numpy writes them) to 32-bit.
  function halfToFloat(h) {
    const out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const x = h[i], sign = x & 0x8000 ? -1 : 1, exp = (x >> 10) & 0x1f, frac = x & 0x3ff;
      out[i] = sign * (exp === 0 ? frac * 2 ** -24 : exp === 31 ? (frac ? NaN : Infinity) : (1 + frac / 1024) * 2 ** (exp - 15));
    }
    return out;
  }
  async function dense(source, query, k) {
    const [v, e] = await Promise.all([vectors(source), embed(query)]);
    const best = new Map();
    for (let p = 0, off = 0; p < v.n; p++, off += v.dim) {
      let s = 0;
      for (let j = 0; j < v.dim; j++) s += v.v[off + j] * e[j];
      const d = v.owner[p];
      if (!(best.get(d) >= s)) best.set(d, s);
    }
    return rank([...best].map(([d, s]) => [v.ids[d], s]), k);
  }

  // Reciprocal rank fusion of TF-IDF and dense, as the notebook's HybridRetriever.
  async function hybrid(source, query, k, depth) {
    const { rrf_k } = (await site()).settings.hybrid;
    const scores = new Map();
    for (const run of await Promise.all([tfidf(source, query, depth), dense(source, query, depth)]))
      run.forEach(([id], i) => scores.set(id, (scores.get(id) || 0) + 1 / (rrf_k + i + 1)));
    return rank(scores, k);
  }

  // ------------------------------------------------------------ time-aware ranking (section 5)
  const MONTHS = Object.fromEntries(["january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december"].map((m, i) => [m, i + 1]));
  Object.assign(MONTHS, { jan: 1, feb: 2, mar: 3, apr: 4, jun: 6, jul: 7, aug: 8, sep: 9, sept: 9, oct: 10, nov: 11, dec: 12 });
  const MONTH_NAMES = Object.keys(MONTHS).sort((a, b) => b.length - a.length).join("|");
  const SCHOOL_YEAR = /\b(19\d\d|20\d\d)\s*[-–/]\s*(\d\d|19\d\d|20\d\d)\b/g;
  const MONTH_YEAR = new RegExp(`\\b(${MONTH_NAMES})\\.?\\s+(?:\\d{1,2}(?:st|nd|rd|th)?,?\\s+)?(19\\d\\d|20\\d\\d)\\b`, "gi");
  const SEASON_YEAR = /\b(spring|summer|fall|autumn|winter)\s+(?:of\s+)?(19\d\d|20\d\d)\b/gi;
  const YEAR = /\b(19\d\d|20\d\d)\b/g;
  const RECENT = /\b(latest|most recent|recent|recently|current|currently|right now|this (?:year|season|semester|month|week)|newest|upcoming|new)\b/;
  const SEASONS = { spring: [[0, 3, 1], [0, 5, 31]], summer: [[0, 6, 1], [0, 8, 31]], fall: [[0, 9, 1], [0, 11, 30]],
                    autumn: [[0, 9, 1], [0, 11, 30]], winter: [[-1, 12, 1], [0, 2, 28]] };
  const iso = (y, m, d) => `${String(y).padStart(4, "0")}-${String(m).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
  const monthEnd = (y, m) => iso(y, m, new Date(Date.UTC(y, m, 0)).getUTCDate());

  function timeScope(question) {
    const spans = [], mentions = [], used = [];
    const add = (start, end, m) => { spans.push([start, end]); mentions.push(m[0]); used.push([m.index, m.index + m[0].length]); };
    for (const m of question.matchAll(SCHOOL_YEAR)) {  // "2025-26": July 2025 to June 2026
      const y1 = +m[1], y2 = m[2].length === 4 ? +m[2] : Math.floor(y1 / 100) * 100 + +m[2];
      if (y2 === y1 + 1) add(iso(y1, 7, 1), iso(y2, 6, 30), m);
    }
    for (const m of question.matchAll(MONTH_YEAR)) {
      const month = MONTHS[m[1].toLowerCase()], year = +m[2];
      add(iso(year, month, 1), monthEnd(year, month), m);
    }
    for (const m of question.matchAll(SEASON_YEAR)) {
      const [[dy1, m1, d1], [dy2, m2, d2]] = SEASONS[m[1].toLowerCase()], year = +m[2];
      add(iso(year + dy1, m1, d1), iso(year + dy2, m2, d2), m);
    }
    for (const m of question.matchAll(YEAR))
      if (!used.some(([s, e]) => s <= m.index && m.index < e)) add(iso(+m[1], 1, 1), iso(+m[1], 12, 31), m);
    return { start: spans.length ? spans.map((s) => s[0]).sort()[0] : null,
             end: spans.length ? spans.map((s) => s[1]).sort().at(-1) : null,
             mentions, recent: !spans.length && RECENT.test(question) };
  }
  function timeAware(hits, scope, byId, k, rrfK = 60) {
    const date = (id) => byId.get(id).date;
    if (scope.start) {
      const inside = hits.filter(([id]) => scope.start <= date(id) && date(id) <= scope.end);
      const chosen = new Set(inside.map(([id]) => id));
      return [...inside, ...hits.filter(([id]) => !chosen.has(id))].slice(0, k);
    }
    if (scope.recent) {
      const idx = hits.map((_, i) => i);
      // Newest first; among equal dates the better-ranked hit first, as the notebook's sort.
      const newest = [...idx].sort((a, b) => (date(hits[b][0]) > date(hits[a][0]) ? 1 : date(hits[b][0]) < date(hits[a][0]) ? -1 : a - b));
      const dateRank = new Map(newest.map((i, r) => [i, r + 1]));
      const fused = [...idx].sort((a, b) => {
        const sa = 1 / (rrfK + a + 1) + 1 / (rrfK + dateRank.get(a)), sb = 1 / (rrfK + b + 1) + 1 / (rrfK + dateRank.get(b));
        return sb - sa || a - b;
      });
      return fused.map((i) => hits[i]).slice(0, k);
    }
    return hits.slice(0, k);
  }

  // ------------------------------------------------------------ the page's requests
  const RETRIEVERS = { bm25, tfidf, dense };
  async function search(p) {
    const source = p.get("source"), question = (p.get("q") || "").trim(), retriever = p.get("retriever") || "hybrid";
    const s = await site();
    if (!s.sources[source] || !["hybrid", "tfidf", "bm25", "dense"].includes(retriever) || !question)
      return [400, { error: "Choose a source and retriever, and type a question." }];
    const k = Math.min(10, Math.max(1, parseInt(p.get("k")) || 3));
    const timeOn = (p.get("time_aware") ?? "1") === "1";
    const filters = { category: p.get("category") || "", tag: p.get("tag") || "",
                      year_from: p.get("year_from") || "", year_to: p.get("year_to") || "" };
    const filtered = Object.values(filters).some(Boolean);
    const { byId, ids } = await articles(source);
    const N = ids.length, RANK_DEPTH = s.settings.rank_depth, timeDepth = s.settings.time_aware.depth;
    const base = (q, n) => retriever === "hybrid" ? hybrid(source, q, n, filtered ? N : s.settings.hybrid.depth)
                                                   : RETRIEVERS[retriever](source, q, n);
    const scope = timeScope(question);
    const engine = async (n) => timeOn ? timeAware(await base(question, Math.max(n, timeDepth)), scope, byId, n) : base(question, n);
    const depth = Math.max(k, RANK_DEPTH);
    let hits;
    if (filtered) {
      const pass = (a) => (!filters.category || a.category === filters.category) && (!filters.tag || a.tags.includes(filters.tag)) &&
        (!filters.year_from || a.date.slice(0, 4) >= filters.year_from) && (!filters.year_to || a.date.slice(0, 4) <= filters.year_to);
      hits = (await engine(N)).filter(([id]) => pass(byId.get(id))).slice(0, depth);
    } else hits = await engine(depth);

    const test = s.questions[source].find((q) => q.question === question);
    const gold = new Set(test ? test.gold_ids : []);
    const name = (retriever === "hybrid" ? "hybrid(tfidf+dense)" : retriever) + (timeOn ? "+time" : "");
    const result = { question, retriever: name, filters,
      time: { ...scope, applied: !!(timeOn && (scope.start || scope.recent)) }, test: null, results: [] };
    if (test) result.test = { id: test.id, answerable: test.answerable, answer: test.answer, gold_count: gold.size,
      found_ranks: hits.slice(0, RANK_DEPTH).flatMap(([id], i) => gold.has(id) ? [i + 1] : []) };
    result.results = hits.slice(0, k).map(([id, score], i) => row(byId.get(id), i + 1, score, gold.has(id)));
    return [200, result];
  }
  const row = (a, rank, score = null, gold = false) =>
    ({ rank, id: a.id, score: score == null ? null : Math.round(score * 1e4) / 1e4, gold, ...a });

  async function browse(p) {
    const source = p.get("source"), kind = p.get("kind"), value = (p.get("value") || "").trim();
    if (!(await site()).sources[source] || !["category", "tag", "mention"].includes(kind) || !value)
      return [400, { error: "Choose a source, a kind (category, tag or mention) and a value." }];
    const offset = Math.max(0, parseInt(p.get("offset")) || 0);
    const { rows } = await articles(source);
    let match;
    if (kind === "category") match = rows.filter((a) => a.category === value);
    else if (kind === "tag") match = rows.filter((a) => a.tags.includes(value));
    else {  // the exact name as whole words, in the headline or text
      const re = new RegExp(`(?<![\\p{L}\\p{N}_])${value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\p{L}\\p{N}_])`, "u");
      match = rows.filter((a) => re.test(a.headline) || a.paragraphs.some((t) => re.test(t)));
    }
    match = [...match].sort((a, b) => (a.date === b.date ? (a.id < b.id ? 1 : -1) : a.date < b.date ? 1 : -1));
    return [200, { kind, value, count: match.length, offset,
                   results: match.slice(offset, offset + 50).map((a, i) => row(a, offset + i + 1)) }];
  }

  async function entities(p) {
    const source = p.get("source"), id = p.get("id");
    const all = await once("entities:" + source, async () => download(`${source}/entities.json`, "the names list"));
    return all[id] ? [200, all[id]] : [400, { error: "Unknown article." }];
  }

  const ROUTES = {
    "/api/sources": async () => [200, (await site()).sources],
    "/api/overview": async () => [200, (await site()).overview],
    "/api/search": search, "/api/browse": browse, "/api/entities": entities,
  };
  window.fetch = async (input, init) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    const route = url.origin === location.origin && ROUTES[url.pathname];
    if (!route) return realFetch(input, init);  // /api/chat, files, other sites
    if (init?.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    let status, body;
    try { [status, body] = await route(url.searchParams); }
    catch (e) { console.error(e); [status, body] = [500, { error: e.message }]; }
    return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json; charset=utf-8" } });
  };

  // The language model: Llama on Cloudflare Workers AI, through this site's /api/chat.
  window.NEWSRAG_SITE = {
    chat: {
      localServers: [],
      claudeModels: [],
      // Workers AI's current models (`npx wrangler ai models list`). Llama 3.1 8B, the local app's
      // model, was retired on 2026-05-30. Also list any model here in functions/api/chat.js.
      serverModels: [
        { id: "@cf/meta/llama-4-scout-17b-16e-instruct", label: "Llama 4 Scout 17B" },
        { id: "@cf/meta/llama-3.3-70b-instruct-fp8-fast", label: "Llama 3.3 70B" },
        { id: "@cf/google/gemma-4-26b-a4b-it", label: "Gemma 4 26B" },
      ],
      defaultModel: "@cf/meta/llama-4-scout-17b-16e-instruct",
      serverHost: "Cloudflare Workers AI",
      serverContextTokens: 16000,  // Llama 3.3 70B reads 24,000 tokens at most; the others far more
    },
  };
  // Exposed for testing.
  window.NEWSRAG_HOSTED = { tokens, timeScope, search, browse };
})();
