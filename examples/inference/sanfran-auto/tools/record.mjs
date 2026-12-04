import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";

const args = Object.fromEntries(process.argv.slice(2).map((a) => {
  const [k, ...v] = a.replace(/^--/, "").split("=");
  return [k, v.join("=") || "1"];
}));
const url = args.url || "http://127.0.0.1:8765/";
const out = resolve(args.out || "recordings/sanfran-auto-demo.mp4");
const limit = Number(args.seconds || 90);
const jobs = Number(args.jobs || 2);
const width = Number(args.width || 1280);
const height = Number(args.height || 720);
const speed = Number(args.speed || 2);
const seed = args.seed || "";
const fps = 30;
const port = Number(args.port || 9377);
const chrome = args.chrome || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

function findFfmpeg() {
  if (args.ffmpeg) return args.ffmpeg;
  for (const dir of (process.env.PATH || "").split(":").concat(["/opt/homebrew/bin", "/usr/local/bin"])) {
    if (dir && existsSync(join(dir, "ffmpeg"))) return join(dir, "ffmpeg");
  }
  const cache = join(homedir(), "Library/Caches/ms-playwright");
  if (existsSync(cache)) {
    for (const name of readdirSync(cache).filter((n) => n.startsWith("ffmpeg")).sort().reverse()) {
      for (const bin of ["ffmpeg-mac", "ffmpeg-linux", "ffmpeg"]) if (existsSync(join(cache, name, bin))) return join(cache, name, bin);
    }
  }
  return null;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ffmpeg = findFfmpeg();
if (!ffmpeg) {
  console.error("No ffmpeg found. Install one (brew install ffmpeg) or pass --ffmpeg=/path/to/ffmpeg.");
  process.exit(1);
}
if (!existsSync(chrome)) {
  console.error("Chrome not found at " + chrome + ". Pass --chrome=/path/to/chrome.");
  process.exit(1);
}
mkdirSync(dirname(out), { recursive: true });

const profile = mkdtempSync(join(tmpdir(), "sanfran-rec-"));
const browser = spawn(chrome, [
  "--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, `--window-size=${width},${height}`,
  "--hide-scrollbars", "--mute-audio", "--no-first-run", "--no-default-browser-check", "--force-device-scale-factor=1", "about:blank",
], { stdio: "ignore" });

let target = null;
for (let i = 0; i < 60 && !target; i++) {
  await sleep(250);
  try {
    const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    target = list.find((t) => t.type === "page");
  } catch {}
}
if (!target) {
  browser.kill();
  console.error("Chrome did not open a debugging port.");
  process.exit(1);
}

const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((res, rej) => {
  ws.onopen = res;
  ws.onerror = rej;
});
let seq = 0;
const waiting = new Map();
let latest = null;
let frames = 0;
const send = (method, params = {}) => new Promise((res) => {
  const id = ++seq;
  waiting.set(id, res);
  ws.send(JSON.stringify({ id, method, params }));
});
ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && waiting.has(msg.id)) {
    waiting.get(msg.id)(msg.result || {});
    waiting.delete(msg.id);
  } else if (msg.method === "Page.screencastFrame") {
    latest = Buffer.from(msg.params.data, "base64");
    frames++;
    send("Page.screencastFrameAck", { sessionId: msg.params.sessionId });
  }
};
const run = (expression) => send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }).then((r) => r.result && r.result.value);

await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url });
await sleep(1500);
await run('api("/api/quit", {})');
await sleep(300);

const codec = out.endsWith(".mp4")
  ? ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
  : ["-c:v", "vp8", "-qmin", "0", "-qmax", "42", "-crf", "8", "-deadline", "realtime", "-speed", "6", "-b:v", "4M", "-threads", "4"];
const encoder = spawn(ffmpeg, ["-loglevel", "error", "-f", "image2pipe", "-framerate", String(fps), "-c:v", "mjpeg", "-i", "-", "-y", "-an", ...codec, out], { stdio: ["pipe", "inherit", "inherit"] });
let broken = "";
encoder.stdin.on("error", (err) => { broken = broken || "encoder pipe: " + err.message; });
encoder.on("exit", (code) => { if (code) broken = broken || "ffmpeg exited with code " + code; });
await send("Page.startScreencast", { format: "jpeg", quality: 88, maxWidth: width, maxHeight: height, everyNthFrame: 1 });
while (!latest) await sleep(50);
const pump = setInterval(() => latest && !broken && encoder.stdin.write(latest), 1000 / fps);
const started = Date.now();

await sleep(3200);
await run(`(() => { const seed = document.getElementById("seed"); if (seed) seed.value = ${JSON.stringify(seed)}; document.querySelector("#title .go").click(); })()`);
await sleep(400);
await run(`api("/api/control", {speed: ${speed}})`);

let done = 0;
while ((Date.now() - started) / 1000 < limit && !broken) {
  await sleep(400);
  const state = await run(`api("/api/state").then((s) => ({stage: s.stage, jobs: (s.history || []).length, label: s.driver && s.driver.label}))`).catch(() => null);
  if (!state) continue;
  if (state.stage === "ending" || (state.jobs >= jobs && state.stage !== "drive")) {
    if (!done) done = Date.now();
    if (Date.now() - done > 4500) break;
  }
}

clearInterval(pump);
await send("Page.stopScreencast");
const summary = await run(`api("/api/summary").then((s) => ({model: s.model, calls: s.driver && s.driver.calls, failures: s.driver && s.driver.failures, history: (s.history || []).map((h) => h.job_id + ":" + h.outcome)}))`).catch(() => null);
await run('api("/api/quit", {})');
if (!broken) {
  encoder.stdin.end();
  await new Promise((res) => encoder.on("close", res));
}
ws.close();
browser.kill();
await sleep(300);
try {
  rmSync(profile, { recursive: true, force: true });
} catch {}
console.log(JSON.stringify({ out, seconds: Math.round((Date.now() - started) / 100) / 10, frames, summary, error: broken || undefined }));
process.exit(broken ? 1 : 0);
