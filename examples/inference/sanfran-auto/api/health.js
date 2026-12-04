const BASE = process.env.CRUSOE_BASE_URL || "https://api.inference.crusoecloud.com/v1";

let cached = null;
let cachedAt = 0;

module.exports = async (req, res) => {
  const reply = (data) => {
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/json");
    res.setHeader("Cache-Control", "no-store");
    res.end(JSON.stringify({ ...data, locked: !!process.env.ACCESS_CODE }));
  };
  const key = (process.env.CRUSOE_API_KEY || "").trim();
  if (!key) return reply({ status: "missing", detail: "" });
  if (cached && Date.now() - cachedAt < 60000) return reply(cached);
  try {
    const r = await fetch(BASE + "/models", { headers: { Authorization: "Bearer " + key }, signal: AbortSignal.timeout(10000) });
    if (r.status === 401 || r.status === 403) cached = { status: "rejected", detail: String(r.status) };
    else if (!r.ok) cached = { status: "error", detail: "HTTP " + r.status };
    else cached = { status: "ok", detail: "" };
  } catch (err) {
    cached = { status: "error", detail: String((err && err.name) || "network") };
  }
  cachedAt = Date.now();
  return reply(cached);
};
