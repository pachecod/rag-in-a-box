// /api/chat: answers with a language model on Cloudflare Workers AI and streams the reply to the page.
// The page sends {model, messages, temperature, max_tokens}; only the models listed here are allowed.
const MODELS = new Set([
  "@cf/meta/llama-4-scout-17b-16e-instruct",
  "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
  "@cf/google/gemma-4-26b-a4b-it",
]);

export async function onRequestPost({ request, env }) {
  let body;
  try { body = await request.json(); } catch { return json({ error: "Expected JSON." }, 400); }
  const { model, messages } = body;
  if (!MODELS.has(model)) return json({ error: `Unknown model: ${model}` }, 400);
  if (!Array.isArray(messages) || !messages.length) return json({ error: "No messages." }, 400);
  try {
    const stream = await env.AI.run(model, {
      messages, stream: true,
      max_tokens: Math.min(2048, Number(body.max_tokens) || 1024),
      temperature: Math.min(2, Math.max(0, Number(body.temperature ?? 0.2))),
    });
    return new Response(stream, { headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-store" } });
  } catch (e) {
    return json({ error: `Workers AI: ${e.message}` }, 502);
  }
}

const json = (data, status) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });
