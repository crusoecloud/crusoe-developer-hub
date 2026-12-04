const BASE = process.env.CRUSOE_BASE_URL || "https://api.inference.crusoecloud.com/v1";
const DEFAULT_MODEL = "zai-org/GLM-5.4";
const EFFORTS = ["none", "low", "medium", "high", "max"];
const MAX_PROMPT = 8000;
const MAX_TOKENS = 900;

const SYSTEM =
  "You are Kai, the wheel of a small heist crew in SanFran Auto, a top-down city driving game. " +
  "You drive one car on a grid of roads. Each tick you move one tile north, south, east or west, or wait. " +
  "Police cars chase you once a job trips the alarm. If a cop reaches your tile you are busted and lose the loot. " +
  "Cops are a little slower than you, so open roads beat dead ends. The pier and the island are dead ends. " +
  "Wanted level drops by one after 5 ticks with every cop more than 6 tiles away. " +
  "To finish a heist you must reach the Garage with no cop within 2 tiles. " +
  "The Fresh Coat shop clears your wanted level for cash if no cop is within 2 tiles. " +
  "One of your four crew members is secretly a police informant. When the informant is on a job, " +
  "the cops are usually waiting before the alarm. Bad luck can also cause an ambush, but rarely. " +
  "Always answer with one JSON object and nothing else.";

const hits = new Map();

function overLimit(ip) {
  const cap = Number(process.env.RATE_LIMIT_PER_MINUTE || 90);
  const minute = Math.floor(Date.now() / 60000);
  const slot = ip + ":" + minute;
  for (const k of hits.keys()) if (!k.endsWith(":" + minute)) hits.delete(k);
  hits.set(slot, (hits.get(slot) || 0) + 1);
  return hits.get(slot) > cap;
}

function allowed(model) {
  const list = (process.env.ALLOWED_MODELS || DEFAULT_MODEL).split(",").map((s) => s.trim()).filter(Boolean);
  return list.includes("*") || list.includes(model);
}

function send(res, status, data) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json");
  res.setHeader("Cache-Control", "no-store");
  res.end(JSON.stringify(data));
}

async function readBody(req) {
  if (req.body !== undefined && req.body !== null) return typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body;
  let raw = "";
  for await (const chunk of req) {
    raw += chunk;
    if (raw.length > 20000) throw new Error("too large");
  }
  return JSON.parse(raw || "{}");
}

module.exports = async (req, res) => {
  if (req.method !== "POST") return send(res, 405, { ok: false, error: "POST only." });
  const key = (process.env.CRUSOE_API_KEY || "").trim();
  if (!key) return send(res, 503, { ok: false, error: "CRUSOE_API_KEY is not set on the server." });
  let body;
  try {
    body = await readBody(req);
  } catch {
    return send(res, 400, { ok: false, error: "The request body was not valid JSON." });
  }
  const code = process.env.ACCESS_CODE;
  if (code && body.code !== code) return send(res, 401, { ok: false, error: "Wrong access code." });
  const ip = String(req.headers["x-forwarded-for"] || (req.socket && req.socket.remoteAddress) || "unknown").split(",")[0].trim();
  if (overLimit(ip)) return send(res, 429, { ok: false, error: "Too many requests. Try again in a minute." });
  const prompt = String(body.prompt || "");
  if (!prompt || prompt.length > MAX_PROMPT) return send(res, 400, { ok: false, error: "The prompt is missing or too long." });
  const model = String(body.model || DEFAULT_MODEL);
  if (!allowed(model)) return send(res, 400, { ok: false, error: "This deployment does not allow the model " + model.slice(0, 80) + "." });

  const base = {
    model,
    messages: [{ role: "system", content: SYSTEM }, { role: "user", content: prompt }],
    temperature: 0.4,
    max_tokens: Math.max(64, Math.min(MAX_TOKENS, Number(body.max_tokens) || MAX_TOKENS)),
  };
  const extra = { response_format: { type: "json_object" } };
  if (EFFORTS.includes(body.effort)) extra.reasoning_effort = body.effort;
  const call = (payload) => fetch(BASE + "/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: "Bearer " + key },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(25000),
  });

  const started = Date.now();
  try {
    let reply = await call({ ...base, ...extra });
    if (reply.status === 400) reply = await call(base);
    if (!reply.ok) return send(res, 502, { ok: false, error: "Crusoe returned HTTP " + reply.status + "." });
    const data = await reply.json();
    const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
    return send(res, 200, {
      ok: true,
      content: message.content || "",
      reasoning: String(message.reasoning || message.reasoning_content || "").slice(0, 600),
      tokens: (data.usage && data.usage.total_tokens) || 0,
      latency_ms: Date.now() - started,
    });
  } catch (err) {
    return send(res, 502, { ok: false, error: "Could not reach Crusoe: " + String((err && err.name) || err) + "." });
  }
};
