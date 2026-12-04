import { createServer } from "node:http";
import { existsSync, readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, extname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const web = join(root, "web");
const arg = process.argv.find((a) => a.startsWith("--port="));
const port = Number((arg && arg.split("=")[1]) || process.env.PORT || 8770);

const names = ["CRUSOE_API_KEY", "CRUSOE_BASE_URL", "ALLOWED_MODELS", "ACCESS_CODE", "RATE_LIMIT_PER_MINUTE"];
const found = new Set();
for (const env of [join(root, ".env"), join(root, "..", ".env")]) {
  if (!existsSync(env)) continue;
  for (const raw of readFileSync(env, "utf8").split("\n")) {
    const row = raw.trim().replace(/^export\s+/, "");
    const cut = row.indexOf("=");
    if (cut < 1) continue;
    const name = row.slice(0, cut).trim();
    const value = row.slice(cut + 1).trim().replace(/^['"]|['"]$/g, "");
    if (names.includes(name) && value && !found.has(name)) {
      process.env[name] = value;
      found.add(name);
    }
  }
}

const require = createRequire(import.meta.url);
const routes = { "/api/chat": require(join(root, "api/chat.js")), "/api/health": require(join(root, "api/health.js")) };
const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml" };

createServer(async (req, res) => {
  const path = req.url.split("?")[0];
  if (routes[path]) return routes[path](req, res);
  const file = resolve(web, "." + (path === "/" ? "/index.html" : path));
  if (!file.startsWith(web + sep)) {
    res.statusCode = 404;
    return res.end("Not found");
  }
  try {
    const data = await readFile(file);
    res.setHeader("Content-Type", types[extname(file)] || "application/octet-stream");
    res.setHeader("Cache-Control", "no-store");
    res.end(data);
  } catch {
    res.statusCode = 404;
    res.end("Not found");
  }
}).listen(port, "127.0.0.1", () => {
  console.log("SanFran Auto (Vercel build) on http://127.0.0.1:" + port + (process.env.CRUSOE_API_KEY ? "" : " (no CRUSOE_API_KEY, the autopilot will drive)"));
});
