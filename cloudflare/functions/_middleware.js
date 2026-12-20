// Password protection for the whole site: every page, data file and /api/chat.
// The browser asks for a user name and password once (HTTP Basic authentication). The password is the
// SITE_PASSWORD secret (set it with `npx wrangler pages secret put SITE_PASSWORD`); any user name works.
export async function onRequest({ request, env, next }) {
  if (!env.SITE_PASSWORD) return new Response("This site has no password set yet (SITE_PASSWORD).", { status: 503 });
  const auth = request.headers.get("Authorization") || "";
  const [scheme, encoded] = auth.split(" ");
  if (scheme === "Basic" && encoded) {
    const decoded = atob(encoded);
    const password = decoded.slice(decoded.indexOf(":") + 1);
    if (await sameText(password, env.SITE_PASSWORD)) {
      const response = await next();
      const out = new Response(response.body, response);
      // "private": shared caches must not keep protected files. The big data files may be reused for an
      // hour; the page and its script are checked every time, so a new deployment shows up on reload.
      const isData = new URL(request.url).pathname.startsWith("/data/");
      out.headers.set("Cache-Control", isData ? "private, max-age=3600" : "private, no-cache");
      return out;
    }
  }
  return new Response("Password required.", {
    status: 401, headers: { "WWW-Authenticate": 'Basic realm="RAG in a Box", charset="UTF-8"' } });
}

// Compares two strings in constant time, by comparing their SHA-256 digests.
async function sameText(a, b) {
  const digest = async (s) => new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(s)));
  const [x, y] = await Promise.all([digest(a), digest(b)]);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}
