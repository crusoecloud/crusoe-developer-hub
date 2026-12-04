const $ = (id) => document.getElementById(id);
const canvas = $("map");
const ctx = canvas.getContext("2d");

const T = 32;
const GW = 30;
const GH = 18;
const LW = GW * T;
const LH = GH * T;
const INK = "#170f2e";
const STILL = matchMedia("(prefers-reduced-motion: reduce)").matches;
const DIRS = { N: [0, -1], S: [0, 1], E: [1, 0], W: [-1, 0] };
const ANGLE = { N: -Math.PI / 2, S: Math.PI / 2, E: 0, W: Math.PI };
const TINTS = ["#ffcdb4", "#f2b3cc", "#cdaaea", "#aa9ae2", "#8f8dda", "#7c83d2"];
const WATER = [63, 127, 224];
const GRADES = { "Bay legend": "S", "Made driver": "A", "Getaway regular": "B", "Street rat": "C", Impounded: "F" };
const ROOFS = {
  B: [[124, 140, 240], [142, 124, 240], [111, 163, 242], [156, 138, 232]],
  D: [[91, 110, 232], [108, 92, 231], [79, 139, 240]],
  N: [[224, 72, 158], [178, 75, 214], [240, 96, 154]],
  K: [[224, 138, 74], [208, 112, 74], [201, 160, 74], [143, 160, 184]],
  H: [[255, 158, 192], [158, 230, 200], [255, 224, 138], [158, 200, 255], [216, 176, 255]],
};
const CAST = {
  "Madame Fog": { tone: "#b9a7ff", skin: "#fbe3d2", shade: "#e8c2b0", hair: "#f1eefb", hairDark: "#b9b3d6", eye: "#8a5cf0", coat: "#2a2147", trim: "#ff4b3e", lips: "#ff4b3e" },
  Kai: { tone: "#ffd93d", skin: "#e8b58c", shade: "#cf9670", hair: "#2a1f45", hairDark: "#120c22", eye: "#ff9e3d", coat: "#2e2a5e", trim: "#ffd93d" },
  Mika: { tone: "#3de0e0", skin: "#fce6d0", shade: "#ebc6ac", hair: "#2bb7c9", hairDark: "#1c8496", eye: "#19a7b8", coat: "#34306a", trim: "#3de0e0" },
  Bruno: { tone: "#ff9e3d", skin: "#c98f68", shade: "#a9714e", hair: "#3a2a24", hairDark: "#241813", eye: "#6b4a2e", coat: "#3a3550", trim: "#ff9e3d" },
  Lola: { tone: "#ff4d8d", skin: "#e9b694", shade: "#d09674", hair: "#ff5fa0", hairDark: "#c93a78", eye: "#d6336c", coat: "#5a2463", trim: "#ffd93d", lips: "#d6336c" },
  Jet: { tone: "#7be06a", skin: "#fbe0c8", shade: "#e9c0a2", hair: "#ffe066", hairDark: "#e0b030", eye: "#2fa36b", coat: "#2f4a5e", trim: "#7be06a" },
};

let state = null;
let menuOpen = null;
let settings = {};
let view = { w: 1, h: 1, dpr: 1, zoom: 1 };
let cam = { x: LW / 2, y: LH / 2 };
let shake = 0;
let cityCache = { key: "", canvas: null, water: "#000" };
let fogA = null;
let fogB = null;
let anim = { t: -1, at: 0, from: {}, to: {}, dur: 260, moved: false };
let seen = { ready: false, busts: 0, ambushed: false, jobs: 0, talk: "", talkAt: 0, face: "", select: "", finale: "" };
let traffic = [];
let lastFrame = performance.now();
const htmlCache = new Map();

function hash(x, y, s = 0) {
  let h = (x * 374761393 + y * 668265263 + s * 2147483647) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}
const css = (c) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
const tone = (c, f) => css(c.map((v) => Math.max(0, Math.min(255, Math.round(v * f)))));
const rgba = (c, a) => `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${a})`;
const money = (n) => "$" + Math.round(n || 0).toLocaleString("en-US");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const PLATFORM = "Crusoe Managed Inference";
const short = (label) => String(label || "").split("/").pop();
const isModel = (d) => d && d.label !== "Autopilot";
const driverName = (d) => (isModel(d) ? short(d.label) + " on " + PLATFORM : "the autopilot");

function set(id, html) {
  if (htmlCache.get(id) !== html) {
    htmlCache.set(id, html);
    $(id).innerHTML = html;
  }
}

function api(path, body) {
  if (!window.SERVER_BACKEND) return window.LocalGame.handle(path, body);
  return fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  }).then((r) => r.json());
}

function eye(cx, side, mood, c, squash) {
  const y = 56;
  const ry = 7.2 * squash;
  const top = y - ry;
  if (mood === "happy") return `<path d="M${cx - 6.5} ${y + 2} Q${cx} ${y - 7} ${cx + 6.5} ${y + 2}" fill="none" stroke="${INK}" stroke-width="2.8" stroke-linecap="round"/>`;
  const small = mood === "nervous" || mood === "angry";
  let s = `<ellipse cx="${cx}" cy="${y}" rx="6.2" ry="${ry}" fill="#fff"/>`;
  s += `<ellipse cx="${cx}" cy="${y + 1}" rx="${small ? 3 : 4.4}" ry="${(small ? 3.8 : 6) * squash}" fill="${c.eye}"/>`;
  s += `<ellipse cx="${cx}" cy="${y + 1.6}" rx="${small ? 1.4 : 2.1}" ry="${(small ? 1.8 : 3.2) * squash}" fill="${INK}"/>`;
  s += `<circle cx="${cx - 1.7}" cy="${y - 2 * squash}" r="1.6" fill="#fff"/>`;
  if (mood === "smirk") {
    s += `<rect x="${cx - 7.5}" y="${top - 2}" width="15" height="${ry * 0.7 + 2}" fill="${c.skin}"/>`;
    s += `<path d="M${cx - 7.5} ${top + ry * 0.7} L${cx + 7.5} ${top + ry * 0.7}" fill="none" stroke="${INK}" stroke-width="2.8" stroke-linecap="round"/>`;
  } else if (mood === "angry") {
    const inner = cx - side * 7.5;
    const outer = cx + side * 7.5;
    s += `<path d="M${outer} ${top - 3} L${inner} ${top - 3} L${inner} ${top + ry * 0.75} L${outer} ${top + 1} Z" fill="${c.skin}"/>`;
    s += `<path d="M${outer} ${top + 1} L${inner} ${top + ry * 0.75}" fill="none" stroke="${INK}" stroke-width="3" stroke-linecap="round"/>`;
  } else {
    s += `<path d="M${cx - 7.5} ${top + 3.2} Q${cx} ${top - 3.4} ${cx + 7.5} ${top + 3.2}" fill="none" stroke="${INK}" stroke-width="2.8" stroke-linecap="round"/>`;
  }
  return s;
}

function brow(cx, side, mood, thick) {
  const y = 44.5;
  if (mood === "happy") return `<path d="M${cx - 6.5} ${y - 1} Q${cx} ${y - 5} ${cx + 6.5} ${y - 1}" fill="none" stroke="${INK}" stroke-width="${thick}" stroke-linecap="round"/>`;
  let yi = y;
  let yo = y;
  if (mood === "angry") { yi = y + 3.5; yo = y - 2.5; }
  if (mood === "nervous") { yi = y - 3; yo = y + 1.5; }
  if (mood === "smirk" && side > 0) { yi = y - 2.5; yo = y - 3.5; }
  return `<path d="M${cx - side * 6.5} ${yi} L${cx + side * 6.5} ${yo}" fill="none" stroke="${INK}" stroke-width="${thick}" stroke-linecap="round"/>`;
}

function mouth(mood, c, name) {
  const line = name === "Bruno" ? "#fff4e0" : c.lips || INK;
  const w = c.lips ? 3 : 2.3;
  if (mood === "happy") return `<path d="M53.5 72 Q60 83 66.5 72 Z" fill="#8a1f3d" stroke="${INK}" stroke-width="2" stroke-linejoin="round"/>` + (name === "Jet" ? '<path d="M56 73 L58 77 L60 73 Z" fill="#fff"/>' : "");
  if (mood === "smirk") return `<path d="M54.5 75 Q61 77.5 66.5 72" fill="none" stroke="${line}" stroke-width="${w}" stroke-linecap="round"/>`;
  if (mood === "angry") return `<path d="M54 76.5 Q60 71.5 66 76.5 L66 79 L54 79 Z" fill="#fff" stroke="${INK}" stroke-width="1.8" stroke-linejoin="round"/><path d="M58 74.6 V79 M62 74.6 V79" stroke="${INK}" stroke-width="1"/>`;
  if (mood === "nervous") return `<path d="M54 75.5 Q56 73.3 58 75.5 T62 75.5 T66 75.5" fill="none" stroke="${line}" stroke-width="${w}" stroke-linecap="round"/>`;
  return `<path d="M56 75 L64 75" fill="none" stroke="${line}" stroke-width="${w}" stroke-linecap="round"/>`;
}

function bust(name, mood = "neutral", crop = "full") {
  const c = CAST[name] || CAST.Kai;
  const big = name === "Bruno";
  const o = `stroke="${INK}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"`;
  const thin = `stroke="${INK}" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"`;
  let back = "";
  let hair = "";
  let gear = "";
  let extra = "";
  let collar = `<path d="M46 98 L60 115 L74 98 L81 101 L60 128 L39 101 Z" fill="${c.trim}" ${o}/>`;
  if (name === "Madame Fog") {
    back = `<path d="M31 112 Q20 26 60 17 Q100 26 89 112 L75 112 L78 42 L42 42 L45 112 Z" fill="${c.hairDark}" ${o}/>`;
    hair = `<path d="M38 54 Q36 22 60 20 Q84 22 82 50 Q76 31 60 31 Q46 33 43 54 Z" fill="${c.hair}" ${o}/>`;
    gear = `<g transform="rotate(-7 60 26)"><ellipse cx="60" cy="28" rx="45" ry="9" fill="#1b1430" ${o}/><path d="M39 28 Q39 4 60 4 Q81 4 81 28 Z" fill="#1b1430" ${o}/><path d="M39.6 21 H80.4 V27.5 H39.6 Z" fill="${c.trim}"/></g>`;
    extra = `<circle cx="36.5" cy="67" r="2.8" fill="#ffd93d" ${thin}/>`;
    collar = `<path d="M30 106 Q60 88 90 106 L96 124 Q60 101 24 124 Z" fill="#f1eefb" ${o}/>`;
  } else if (name === "Kai") {
    hair = `<path d="M36 52 L29 35 L38 37 L35 20 L46 29 L49 10 L58 25 L66 8 L70 25 L83 15 L80 31 L91 31 L84 52 L80 41 L74 48 L68 37 L62 48 L56 37 L50 48 L44 39 L40 50 Z" fill="${c.hair}" ${o}/><path d="M62 46 L58.8 26 L65.8 11 L68 36.5 Z" fill="${c.trim}"/>`;
  } else if (name === "Mika") {
    back = `<path d="M33 80 Q24 22 60 16 Q96 22 87 80 L77 82 L78 42 L42 42 L43 82 Z" fill="${c.hairDark}" ${o}/>`;
    hair = `<path d="M38 52 Q35 21 60 20 Q85 21 82 52 L76 41 L70 50 L64 39 L56 50 L50 39 L44 50 Z" fill="${c.hair}" ${o}/>`;
    gear = `<path d="M30 56 Q27 7 60 7 Q93 7 90 56" fill="none" stroke="${INK}" stroke-width="8" stroke-linecap="round"/><path d="M30 56 Q27 7 60 7 Q93 7 90 56" fill="none" stroke="#fff4e0" stroke-width="4" stroke-linecap="round"/><rect x="23" y="46" width="12" height="22" rx="5" fill="#ff4d8d" ${o}/><rect x="85" y="46" width="12" height="22" rx="5" fill="#ff4d8d" ${o}/>`;
    extra = `<circle cx="49" cy="56" r="9.2" fill="rgba(255,255,255,.16)" ${thin}/><circle cx="71" cy="56" r="9.2" fill="rgba(255,255,255,.16)" ${thin}/><path d="M58.2 56 H61.8" ${thin}/>`;
  } else if (name === "Bruno") {
    hair = `<path d="M36 44 Q35 15 60 15 Q85 15 84 44 Q78 29 60 29 Q42 29 36 44 Z" fill="${c.hair}" ${o}/><path d="M36 62 Q36 79 48 85 L54 88 Q60 89 66 88 L72 85 Q84 79 84 62 Q81 71 72 70 Q60 66 48 70 Q39 71 36 62 Z" fill="${c.hair}" ${o}/>`;
    extra = `<path d="M75 43 L80 66 M74 51 L81 49 M75.5 59 L82 57" fill="none" stroke="#f3d9c8" stroke-width="1.6" stroke-linecap="round"/>`;
  } else if (name === "Lola") {
    back = `<path d="M26 124 Q8 84 24 52 Q22 13 60 12 Q98 13 96 52 Q112 84 94 124 Q84 104 87 82 L80 42 L40 42 L33 82 Q36 104 26 124 Z" fill="${c.hairDark}" ${o}/>`;
    hair = `<path d="M38 54 Q33 21 60 20 Q87 21 82 54 Q80 37 66 31 Q57 46 38 54 Z" fill="${c.hair}" ${o}/>`;
    extra = `<circle cx="35.5" cy="70" r="5.5" fill="none" stroke="${INK}" stroke-width="4.4"/><circle cx="35.5" cy="70" r="5.5" fill="none" stroke="#ffd93d" stroke-width="2"/><circle cx="84.5" cy="70" r="5.5" fill="none" stroke="${INK}" stroke-width="4.4"/><circle cx="84.5" cy="70" r="5.5" fill="none" stroke="#ffd93d" stroke-width="2"/><circle cx="72.5" cy="71" r="1.1" fill="${INK}"/><path d="M41.5 52 L38 49.5 M78.5 52 L82 49.5" fill="none" stroke="${INK}" stroke-width="2" stroke-linecap="round"/>`;
  } else if (name === "Jet") {
    hair = `<path d="M36 52 L27 33 L38 36 L33 17 L46 28 L48 8 L58 24 L67 6 L70 24 L85 13 L81 31 L93 31 L84 52 L78 40 L70 46 L62 38 L54 46 L46 38 L40 48 Z" fill="${c.hair}" ${o}/>`;
    gear = `<path d="M37 29.5 H83 V36 H37 Z" fill="${INK}"/><ellipse cx="49" cy="32.5" rx="9.5" ry="6.4" fill="#3de0e0" ${o}/><ellipse cx="71" cy="32.5" rx="9.5" ry="6.4" fill="#3de0e0" ${o}/><path d="M44 31 L48 29 M66 31 L70 29" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/>`;
  }
  const face = big
    ? "M36 44 Q36 22 60 22 Q84 22 84 44 L84 64 Q84 78 72 84 L66 87 Q60 88 54 87 L48 84 Q36 78 36 64 Z"
    : "M38 46 Q38 22 60 22 Q82 22 82 46 L82 58 Q82 70 71 79 L65 84 Q60 87 55 84 L49 79 Q38 70 38 58 Z";
  const body = big
    ? "M0 150 L5 118 Q11 98 44 94 L76 94 Q109 98 115 118 L120 150 Z"
    : "M10 150 L15 123 Q20 103 46 98 L74 98 Q100 103 105 123 L110 150 Z";
  const neck = big ? "M47 78 L47 100 Q60 108 73 100 L73 78 Z" : "M52 78 L52 100 Q60 107 68 100 L68 78 Z";
  const squash = big ? 0.7 : 1;
  let fx = "";
  if (mood === "angry") fx = '<path d="M90 16 Q94 20 90 24 M100 16 Q96 20 100 24 M91 14 Q95 18 99 14 M91 26 Q95 22 99 26" fill="none" stroke="#ff4b3e" stroke-width="2.6" stroke-linecap="round"/>';
  if (mood === "nervous") fx = `<path d="M92 36 Q98 46 92 50 Q86 46 92 36 Z" fill="#9fe8ff" ${thin}/>`;
  if (mood === "happy") fx = `<path d="M97 18 L99.5 25 L106 27 L99.5 29 L97 36 L94.5 29 L88 27 L94.5 25 Z" fill="#ffd93d" ${thin}/>`;
  const blush = mood === "happy" || name === "Lola" ? '<ellipse cx="46" cy="67" rx="5" ry="2.6" fill="#ff7aa8" opacity=".5"/><ellipse cx="74" cy="67" rx="5" ry="2.6" fill="#ff7aa8" opacity=".5"/>' : "";
  const box = crop === "head" ? "20 4 80 80" : crop === "card" ? "0 0 120 104" : "0 0 120 150";
  const bg = crop === "full" ? "" : `<rect x="0" y="0" width="120" height="150" fill="${c.tone}"/><circle cx="60" cy="54" r="50" fill="rgba(255,255,255,.3)"/>`;
  return `<svg viewBox="${box}" role="img" aria-label="${esc(name)}">${bg}${back}<path d="${body}" fill="${c.coat}" ${o}/>${collar}<path d="${neck}" fill="${c.skin}" ${o}/><path d="${big ? "M47 82 Q60 94 73 82 L73 79 L47 79 Z" : "M52 82 Q60 92 68 82 L68 79 L52 79 Z"}" fill="${c.shade}"/><ellipse cx="${big ? 35.5 : 37.5}" cy="57" rx="4" ry="6" fill="${c.skin}" ${o}/><ellipse cx="${big ? 84.5 : 82.5}" cy="57" rx="4" ry="6" fill="${c.skin}" ${o}/><path d="${face}" fill="${c.skin}" ${o}/>${big ? "" : `<path d="M82 46 L82 58 Q82 70 71 79 L65 84 Q73 73 75 58 Z" fill="${c.shade}" opacity=".5"/>`}${hair}${gear}${eye(49, -1, mood, c, squash)}${eye(71, 1, mood, c, squash)}${brow(49, -1, mood, big ? 3.6 : 2.4)}${brow(71, 1, mood, big ? 3.6 : 2.4)}<path d="M60 64 L58.6 68.4" fill="none" stroke="${INK}" stroke-width="1.6" stroke-linecap="round"/>${blush}${mouth(mood, c, name)}${extra}${fx}</svg>`;
}

const isRoad = (grid, x, y) => y >= 0 && y < GH && x >= 0 && x < GW && ".:=".includes(grid[y][x]);
const isWater = (grid, x, y) => y < 0 || y >= GH || x < 0 || x >= GW || grid[y][x] === "~";
const roadCount = (grid, x, y) => Object.values(DIRS).filter(([dx, dy]) => isRoad(grid, x + dx, y + dy)).length;

function paintTile(g, grid, x, y, ch, windows) {
  const px = x * T;
  const py = y * T;
  if (ch === ".") { g.fillStyle = "#575090"; g.fillRect(px, py, T, T); return; }
  if (ch === "=") { g.fillStyle = "#6a639e"; g.fillRect(px, py, T, T); return; }
  if (ch === ":") {
    g.fillStyle = "#c98a4e";
    g.fillRect(px, py, T, T);
    g.fillStyle = "rgba(23, 15, 46, 0.4)";
    for (let i = 8; i < T; i += 8) g.fillRect(px + i, py, 1.2, T);
    return;
  }
  if (ch === "S") {
    g.fillStyle = "#f6d79c";
    g.fillRect(px, py, T, T);
    if (hash(x, y, 8) > 0.66) {
      const cx = px + 8 + hash(x, y, 9) * 16;
      const cy = py + 10 + hash(x, y, 10) * 10;
      const shade = ["#ff4d8d", "#3de0e0", "#ffd93d"][Math.floor(hash(x, y, 11) * 3)];
      for (let k = 0; k < 6; k++) {
        g.fillStyle = k % 2 ? "#fff4e0" : shade;
        g.beginPath();
        g.moveTo(cx, cy);
        g.arc(cx, cy, 6.5, (k * Math.PI) / 3, ((k + 1) * Math.PI) / 3);
        g.fill();
      }
      g.strokeStyle = INK;
      g.lineWidth = 1.5;
      g.beginPath();
      g.arc(cx, cy, 6.5, 0, Math.PI * 2);
      g.stroke();
    }
    return;
  }
  if (ch === "P") {
    g.fillStyle = "#5fd08f";
    g.fillRect(px, py, T, T);
    for (let i = 0; i < 3; i++) {
      const cx = px + 7 + hash(x, y, i) * 18;
      const cy = py + 7 + hash(x, y, i + 4) * 18;
      const r = 5.5 + hash(x, y, i + 8) * 2;
      g.fillStyle = "#2fa86e";
      g.strokeStyle = INK;
      g.lineWidth = 1.6;
      g.beginPath();
      g.arc(cx, cy, r, 0, Math.PI * 2);
      g.fill();
      g.stroke();
      g.strokeStyle = "#9af0c0";
      g.beginPath();
      g.arc(cx, cy, r - 2.6, Math.PI * 1.05, Math.PI * 1.6);
      g.stroke();
    }
    return;
  }
  g.fillStyle = "#a59ede";
  g.fillRect(px, py, T, T);
  const l = isRoad(grid, x - 1, y) ? 4 : 1.5;
  const r = isRoad(grid, x + 1, y) ? 4 : 1.5;
  const t = isRoad(grid, x, y - 1) ? 4 : 1.5;
  const b = isRoad(grid, x, y + 1) ? 4 : 1.5;
  const bx = px + l;
  const by = py + t;
  const bw = T - l - r;
  const bh = T - t - b;
  const pal = ROOFS[ch] || ROOFS.B;
  const roof = pal[Math.floor(hash(x, y, 1) * pal.length) % pal.length];
  const h = { D: 10, N: 8, B: 7, K: 5, H: 6 }[ch] || 7;
  g.fillStyle = "rgba(23, 15, 46, 0.28)";
  g.fillRect(bx + 4, by + 4, bw, bh);
  g.fillStyle = tone(roof, 0.58);
  g.fillRect(bx, by + bh - h, bw, h);
  g.fillStyle = css(roof);
  g.fillRect(bx, by, bw, bh - h);
  g.fillStyle = "rgba(255, 255, 255, 0.3)";
  g.fillRect(bx, by, bw, 2);
  g.fillRect(bx, by, 2, bh - h);
  const rh = bh - h;
  const d = hash(x, y, 2);
  g.strokeStyle = INK;
  g.lineWidth = 1.4;
  if (ch === "H") {
    g.fillStyle = tone(roof, 0.8);
    g.fillRect(bx + bw / 2, by, bw / 2, rh);
    g.beginPath();
    g.moveTo(bx + bw / 2, by);
    g.lineTo(bx + bw / 2, by + rh);
    g.stroke();
    g.fillStyle = "#fff4e0";
    g.fillRect(bx + 4, by + 3, 4, 4);
    g.strokeRect(bx + 4, by + 3, 4, 4);
  } else if (ch === "K") {
    g.strokeStyle = tone(roof, 0.72);
    g.lineWidth = 1.5;
    for (let i = 5; i < bw - 2; i += 5) {
      g.beginPath();
      g.moveTo(bx + i, by + 2);
      g.lineTo(bx + i, by + rh - 1);
      g.stroke();
    }
  } else if (ch === "N") {
    const neon = d > 0.5 ? "#ff7ab8" : "#7af5f0";
    windows.push({ x: bx + 4, y: by + 4, w: bw - 8, h: 4.5, c: neon, always: true });
    windows.push({ x: bx + 4, y: by + 11, w: (bw - 8) * 0.55, h: 3, c: d > 0.5 ? "#7af5f0" : "#ffe27a", always: true });
  } else if (ch === "D" && d > 0.55) {
    g.strokeStyle = "#fff4e0";
    g.lineWidth = 1.6;
    g.beginPath();
    g.arc(bx + bw / 2, by + rh / 2, Math.min(bw, rh) * 0.28, 0, Math.PI * 2);
    g.stroke();
  } else {
    g.fillStyle = tone(roof, 0.74);
    const ax = bx + 4 + d * (bw - 14);
    g.fillRect(ax, by + 4, 7, 5);
    g.strokeRect(ax, by + 4, 7, 5);
  }
  g.strokeStyle = INK;
  g.lineWidth = 1.7;
  g.strokeRect(bx, by, bw, bh);
  g.beginPath();
  g.moveTo(bx, by + bh - h);
  g.lineTo(bx + bw, by + bh - h);
  g.stroke();
  const n = Math.max(2, Math.floor(bw / 8));
  const cell = (bw - 5) / n;
  for (let i = 0; i < n; i++) {
    const tint = ["#ffe27a", "#ffe27a", "#9ff3f0", "#ffb3d1"][Math.floor(hash(x * 5 + i, y, 6) * 4)];
    windows.push({ x: bx + 3.5 + i * cell, y: by + bh - h + 2.2, w: cell - 2.5, h: h - 4.4, c: tint, k: hash(x * 3 + i, y * 7, 5) });
  }
}

function paintCity(grid, tod) {
  const K = 3;
  const off = document.createElement("canvas");
  off.width = LW * K;
  off.height = LH * K;
  const g = off.getContext("2d");
  g.scale(K, K);
  g.lineJoin = "round";
  g.lineCap = "round";
  g.fillStyle = css(WATER);
  g.fillRect(0, 0, LW, LH);
  for (let y = 0; y < GH; y++) {
    for (let x = 0; x < GW; x++) {
      if (grid[y][x] !== "~") continue;
      if (hash(x, y, 1) > 0.45) {
        const wx = x * T + 3 + hash(x, y, 2) * 10;
        const wy = y * T + 8 + hash(x, y, 3) * 16;
        g.strokeStyle = "rgba(200, 230, 255, 0.6)";
        g.lineWidth = 1.7;
        g.beginPath();
        g.moveTo(wx, wy);
        g.quadraticCurveTo(wx + 4, wy - 3.5, wx + 8, wy);
        g.quadraticCurveTo(wx + 12, wy + 3.5, wx + 16, wy);
        g.stroke();
      }
      if (hash(x, y, 4) > 0.88) {
        const sx = x * T + 6 + hash(x, y, 5) * 20;
        const sy = y * T + 6 + hash(x, y, 6) * 20;
        g.fillStyle = "#fff";
        g.beginPath();
        g.moveTo(sx, sy - 4);
        g.lineTo(sx + 1.2, sy - 1.2);
        g.lineTo(sx + 4, sy);
        g.lineTo(sx + 1.2, sy + 1.2);
        g.lineTo(sx, sy + 4);
        g.lineTo(sx - 1.2, sy + 1.2);
        g.lineTo(sx - 4, sy);
        g.lineTo(sx - 1.2, sy - 1.2);
        g.fill();
      }
    }
  }
  const windows = [];
  for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) if (grid[y][x] !== "~") paintTile(g, grid, x, y, grid[y][x], windows);
  for (let y = 0; y < GH; y++) {
    for (let x = 0; x < GW; x++) {
      const ch = grid[y][x];
      const px = x * T;
      const py = y * T;
      if (ch === "=") {
        g.fillStyle = "#ff5a3c";
        g.strokeStyle = INK;
        g.lineWidth = 1.4;
        for (const [dy, oy] of [[-1, 0], [1, T - 5]]) {
          if (isRoad(grid, x, y + dy)) continue;
          g.fillRect(px, py + oy, T, 5);
          g.strokeRect(px, py + oy, T, 5);
          if (x % 2 === 1) {
            g.fillRect(px + 11, py + oy - 2, 10, 9);
            g.strokeRect(px + 11, py + oy - 2, 10, 9);
          }
        }
      }
      if (ch !== ".") continue;
      const hz = isRoad(grid, x - 1, y) || isRoad(grid, x + 1, y);
      const vt = isRoad(grid, x, y - 1) || isRoad(grid, x, y + 1);
      g.fillStyle = "rgba(255, 244, 224, 0.82)";
      if (hz && !vt) {
        g.fillRect(px + 5, py + 15, 9, 2);
        g.fillRect(px + 20, py + 15, 9, 2);
        for (const [dx, ox] of [[-1, 2], [1, T - 7]]) {
          if (isRoad(grid, x + dx, y) && roadCount(grid, x + dx, y) >= 3) for (let k = 0; k < 5; k++) g.fillRect(px + ox, py + 3.5 + k * 5.6, 5, 2.6);
        }
      } else if (vt && !hz) {
        g.fillRect(px + 15, py + 5, 2, 9);
        g.fillRect(px + 15, py + 20, 2, 9);
        for (const [dy, oy] of [[-1, 2], [1, T - 7]]) {
          if (isRoad(grid, x, y + dy) && roadCount(grid, x, y + dy) >= 3) for (let k = 0; k < 5; k++) g.fillRect(px + 3.5 + k * 5.6, py + oy, 2.6, 5);
        }
      }
    }
  }
  for (let y = 0; y < GH; y++) {
    for (let x = 0; x < GW; x++) {
      if (grid[y][x] === "~") continue;
      const px = x * T;
      const py = y * T;
      const edges = [[0, -1, px, py, px + T, py, 0, -3.5], [0, 1, px, py + T, px + T, py + T, 0, 3.5], [-1, 0, px, py, px, py + T, -3.5, 0], [1, 0, px + T, py, px + T, py + T, 3.5, 0]];
      for (const [dx, dy, x1, y1, x2, y2, fx, fy] of edges) {
        if (!isWater(grid, x + dx, y + dy)) continue;
        g.strokeStyle = "rgba(255, 255, 255, 0.75)";
        g.lineWidth = 1.6;
        g.beginPath();
        g.moveTo(x1 + fx, y1 + fy);
        g.lineTo(x2 + fx, y2 + fy);
        g.stroke();
        g.strokeStyle = INK;
        g.lineWidth = 2.4;
        g.beginPath();
        g.moveTo(x1, y1);
        g.lineTo(x2, y2);
        g.stroke();
      }
    }
  }
  g.globalCompositeOperation = "multiply";
  g.fillStyle = TINTS[tod];
  g.fillRect(0, 0, LW, LH);
  g.globalCompositeOperation = "source-over";
  const lit = 0.3 + tod * 0.13;
  for (const w of windows) {
    if (!w.always && w.k > lit) continue;
    g.fillStyle = w.c;
    g.fillRect(w.x, w.y, w.w, w.h);
  }
  g.globalCompositeOperation = "lighter";
  for (let y = 0; y < GH; y++) {
    for (let x = 0; x < GW; x++) {
      if (grid[y][x] !== "." || roadCount(grid, x, y) < 3) continue;
      const cx = x * T + T / 2;
      const cy = y * T + T / 2;
      const glow = g.createRadialGradient(cx, cy, 0, cx, cy, 46);
      glow.addColorStop(0, `rgba(255, 196, 120, ${0.12 + tod * 0.04})`);
      glow.addColorStop(1, "rgba(255, 196, 120, 0)");
      g.fillStyle = glow;
      g.fillRect(cx - 46, cy - 46, 92, 92);
    }
  }
  g.globalCompositeOperation = "source-over";
  const tint = TINTS[tod].match(/[0-9a-f]{2}/gi).map((v) => parseInt(v, 16));
  return { canvas: off, water: css(WATER.map((v, i) => Math.round((v * tint[i]) / 255))) };
}

function city(grid, tod) {
  const t = clamp(tod, 0, 5);
  if (cityCache.key !== "t" + t) cityCache = { key: "t" + t, ...paintCity(grid, t) };
  return cityCache;
}

function makeFog(seed) {
  const W = 1280;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = LH;
  const g = c.getContext("2d");
  for (let i = 0; i < 40; i++) {
    const x = hash(i, seed) * W;
    const y = Math.pow(hash(i, seed + 1), 1.5) * LH;
    const rx = 110 + hash(i, seed + 2) * 220;
    const ry = rx * (0.26 + hash(i, seed + 3) * 0.18);
    const a = 0.05 + hash(i, seed + 4) * 0.09;
    for (const dx of [-W, 0, W]) {
      g.save();
      g.translate(x + dx, y);
      g.scale(1, ry / rx);
      const grad = g.createRadialGradient(0, 0, 0, 0, 0, rx);
      grad.addColorStop(0, `rgba(255, 244, 236, ${a})`);
      grad.addColorStop(1, "rgba(255, 244, 236, 0)");
      g.fillStyle = grad;
      g.beginPath();
      g.arc(0, 0, rx, 0, Math.PI * 2);
      g.fill();
      g.restore();
    }
  }
  return c;
}

function track(game) {
  if (game.t === anim.t) return;
  const now = performance.now();
  const from = {};
  for (const k in anim.to) from[k] = pos(k, now);
  const to = { player: { x: game.player.x, y: game.player.y } };
  for (const c of game.cops) to["c" + c.id] = { x: c.x, y: c.y };
  for (const k in to) if (!from[k] || Math.abs(from[k].x - to[k].x) + Math.abs(from[k].y - to[k].y) > 3) from[k] = { ...to[k] };
  const moved = Math.abs(from.player.x - to.player.x) + Math.abs(from.player.y - to.player.y) > 0.05;
  anim = { t: game.t, at: now, from, to, dur: Math.min(state.tick_ms || 260, 420), moved };
}

function pos(k, now) {
  const a = anim.from[k];
  const b = anim.to[k];
  if (!b) return a;
  if (!a) return b;
  const p = Math.min(1, (now - anim.at) / anim.dur);
  return { x: a.x + (b.x - a.x) * p, y: a.y + (b.y - a.y) * p };
}

function seedTraffic(grid) {
  const roads = [];
  for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) if (grid[y][x] === ".") roads.push([x, y]);
  traffic = [];
  for (let i = 0; i < 10; i++) {
    const [x, y] = roads[Math.floor(hash(i, 3, 11) * roads.length) % roads.length];
    const car = { x, y, d: "E", p: 0, v: 1.5 + hash(i, 5, 2) * 1.8, kind: i === 0 ? "cop" : "civ", hue: i };
    turn(grid, car);
    traffic.push(car);
  }
}

function turn(grid, car) {
  const back = { N: "S", S: "N", E: "W", W: "E" }[car.d];
  const ok = (k) => isRoad(grid, car.x + DIRS[k][0], car.y + DIRS[k][1]) && grid[car.y + DIRS[k][1]][car.x + DIRS[k][0]] === ".";
  let opts = Object.keys(DIRS).filter((k) => k !== back && ok(k));
  if (!opts.length) opts = [back];
  if (!(opts.includes(car.d) && Math.random() < 0.7)) car.d = opts[Math.floor(Math.random() * opts.length)];
}

function moveTraffic(grid, dt) {
  for (const car of traffic) {
    car.p += car.v * dt;
    while (car.p >= 1) {
      car.p -= 1;
      car.x += DIRS[car.d][0];
      car.y += DIRS[car.d][1];
      turn(grid, car);
    }
  }
}

function rr(x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawCar(x, y, heading, kind, now, hue = 0) {
  const cx = x * T + T / 2;
  const cy = y * T + T / 2;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.fillStyle = "rgba(23, 15, 46, 0.32)";
  ctx.beginPath();
  ctx.ellipse(2, 4, 14, 9, ANGLE[heading], 0, Math.PI * 2);
  ctx.fill();
  ctx.rotate(ANGLE[heading]);
  const body = kind === "kai" ? "#ffd93d" : kind === "cop" ? "#fdfbff" : ["#ff7ab8", "#7af5f0", "#b9a7ff", "#ff9e3d", "#9ee6c8"][hue % 5];
  ctx.lineWidth = 2;
  ctx.strokeStyle = INK;
  ctx.fillStyle = body;
  rr(-14, -8, 28, 16, 5.5);
  ctx.fill();
  ctx.stroke();
  if (kind === "kai") {
    ctx.fillStyle = "#ff4d8d";
    ctx.fillRect(-13, -2, 26, 4);
    ctx.fillStyle = INK;
    ctx.fillRect(-15.5, -9, 3.5, 18);
  }
  if (kind === "cop") {
    ctx.fillStyle = "#4c8dff";
    rr(4, -8, 10, 16, 5);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#4c8dff";
    ctx.fillRect(-13, -7, 5, 14);
  }
  ctx.fillStyle = "#241a4a";
  rr(-6, -6, 12, 12, 3);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "rgba(158, 243, 240, 0.9)";
  ctx.fillRect(2.5, -4.5, 2, 9);
  ctx.fillStyle = "#fff4e0";
  ctx.fillRect(11.5, -6.5, 2, 3.4);
  ctx.fillRect(11.5, 3.1, 2, 3.4);
  if (kind === "cop") {
    const on = STILL ? 0 : Math.floor(now / 160) % 2;
    ctx.fillStyle = on ? "#ff4b3e" : "#4c8dff";
    ctx.fillRect(-2, -6, 3.4, 6);
    ctx.fillStyle = on ? "#4c8dff" : "#ff4b3e";
    ctx.fillRect(-2, 0, 3.4, 6);
  }
  ctx.restore();
}

function glow(cx, cy, r, color, a) {
  const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
  g.addColorStop(0, rgba(color, a));
  g.addColorStop(1, rgba(color, 0));
  ctx.fillStyle = g;
  ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
}

function beam(cx, cy, heading, len, half, a) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(ANGLE[heading]);
  const g = ctx.createLinearGradient(10, 0, len, 0);
  g.addColorStop(0, `rgba(255, 240, 190, ${a})`);
  g.addColorStop(1, "rgba(255, 240, 190, 0)");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.moveTo(10, -4);
  ctx.lineTo(len, -half);
  ctx.lineTo(len, half);
  ctx.lineTo(10, 4);
  ctx.fill();
  ctx.restore();
}

function pin(cx, cy, fill, glyph, now, big) {
  const bob = STILL ? 0 : Math.sin(now / 280 + cx) * 2.2;
  const r = big ? 12 : 8.5;
  const top = cy - (big ? 26 : 19) + bob;
  ctx.fillStyle = "rgba(23, 15, 46, 0.3)";
  ctx.beginPath();
  ctx.ellipse(cx, cy + 3, r * 0.75, 3, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = fill;
  ctx.strokeStyle = INK;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(cx - r * 0.6, top + r * 0.6);
  ctx.lineTo(cx, cy - 2 + bob * 0.3);
  ctx.lineTo(cx + r * 0.6, top + r * 0.6);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, top, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = INK;
  ctx.font = `italic ${big ? 16 : 11}px "SFA Display", Impact, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(glyph, cx - 0.5, top + 0.8);
}

function plate(text, cx, cy) {
  ctx.font = '700 9.5px "Avenir Next", "Segoe UI", sans-serif';
  const w = ctx.measureText(text).width + 12;
  ctx.fillStyle = INK;
  rr(cx - w / 2, cy, w, 14, 3);
  ctx.fill();
  ctx.fillStyle = "#fff4e0";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, cx, cy + 7.4);
}

function planTiles(s) {
  const r = s.radio;
  const g = s.game;
  if (!r || r.what !== "drive" || !r.moves || s.stage !== "drive") return [];
  const done = Math.max(0, g.t - r.t - (r.respray ? 1 : 0));
  let x = g.player.x;
  let y = g.player.y;
  const out = [];
  r.moves.slice(done).forEach((m, i) => {
    const d = DIRS[m];
    if (!d) return;
    const steps = r.nitro && done === 0 && i === 0 ? 2 : 1;
    for (let k = 0; k < steps; k++) {
      if (!isRoad(g.grid, x + d[0], y + d[1])) return;
      x += d[0];
      y += d[1];
      out.push([x, y]);
    }
  });
  return out;
}

function focusLines(now, strength) {
  const W = canvas.width;
  const H = canvas.height;
  const cx = W / 2;
  const cy = H / 2;
  const R = Math.hypot(cx, cy);
  const seed = STILL ? 1 : Math.floor(now / 85);
  ctx.fillStyle = `rgba(255, 244, 224, ${0.1 + 0.05 * strength})`;
  for (let i = 0; i < 44; i++) {
    const a = hash(i, seed, 1) * Math.PI * 2;
    const w = 0.006 + hash(i, seed, 2) * 0.02;
    const inner = R * (0.66 + hash(i, seed, 3) * 0.24 - strength * 0.025);
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a - w) * R * 1.1, cy + Math.sin(a - w) * R * 1.1);
    ctx.lineTo(cx + Math.cos(a + w) * R * 1.1, cy + Math.sin(a + w) * R * 1.1);
    ctx.lineTo(cx + Math.cos(a) * inner, cy + Math.sin(a) * inner);
    ctx.fill();
  }
}

function resize() {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  view = { w: innerWidth, h: innerHeight, dpr, zoom: clamp(Math.sqrt((innerWidth * innerHeight) / 300), 34, 78) / T };
  canvas.width = Math.round(view.w * dpr);
  canvas.height = Math.round(view.h * dpr);
}

function frame(now) {
  requestAnimationFrame(frame);
  const s = state;
  if (!s || !s.game) return;
  const g = s.game;
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  const stage = document.body.dataset.stage;
  const menu = stage === "menu";
  const town = city(g.grid, menu ? 1 : g.tod);
  if (!fogA) {
    fogA = makeFog(3);
    fogB = makeFog(17);
  }
  if (menu && !traffic.length) seedTraffic(g.grid);
  if (menu && !STILL) moveTraffic(g.grid, dt);

  const z = view.zoom;
  const me = pos("player", now) || g.player;
  let tx;
  let ty;
  if (menu) {
    const t = STILL ? 0 : now / 1000;
    tx = LW * (0.5 + 0.22 * Math.cos(t * 0.06));
    ty = LH * (0.5 + 0.16 * Math.sin(t * 0.09));
  } else {
    const d = DIRS[g.player.h] || [0, 0];
    const lead = stage === "drive" ? 1.8 : 0;
    tx = (me.x + 0.5 + d[0] * lead) * T;
    ty = (me.y + 0.5 + d[1] * lead) * T;
  }
  const halfW = view.w / 2 / z;
  const halfH = view.h / 2 / z;
  const pad = 40;
  tx = LW + pad * 2 <= halfW * 2 ? LW / 2 : clamp(tx, halfW - pad, LW - halfW + pad);
  ty = LH + pad * 2 <= halfH * 2 ? LH / 2 : clamp(ty, halfH - pad, LH - halfH + pad);
  const ease = Math.min(1, dt * (menu ? 1 : 3.4));
  cam.x += (tx - cam.x) * ease;
  cam.y += (ty - cam.y) * ease;
  shake *= 0.88;
  const sx = STILL ? 0 : (Math.random() - 0.5) * shake;
  const sy = STILL ? 0 : (Math.random() - 0.5) * shake;

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.fillStyle = town.water;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const k = view.dpr * z;
  ctx.setTransform(k, 0, 0, k, view.dpr * (view.w / 2 + sx) - cam.x * k, view.dpr * (view.h / 2 + sy) - cam.y * k);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(town.canvas, 0, 0, LW, LH);

  const driving = stage === "drive";
  const route = menu ? [] : planTiles(s);
  route.forEach(([x, y], i) => {
    ctx.fillStyle = "#ffd93d";
    ctx.strokeStyle = INK;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(x * T + T / 2, y * T + T / 2, i === route.length - 1 ? 5 : 3.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });

  if (driving && g.objective) {
    const ox = g.objective.x * T + T / 2;
    const oy = g.objective.y * T + T / 2;
    const p = STILL ? 0.4 : (now / 800) % 1;
    ctx.strokeStyle = `rgba(61, 224, 224, ${1 - p})`;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.ellipse(ox, oy, 8 + p * 22, (8 + p * 22) * 0.62, 0, 0, Math.PI * 2);
    ctx.stroke();
  }

  if (menu) {
    for (const car of traffic) drawCar(car.x + DIRS[car.d][0] * car.p, car.y + DIRS[car.d][1] * car.p, car.d, car.kind, now, car.hue);
  } else {
    const cops = g.cops.map((c) => ({ ...c, p: pos("c" + c.id, now) || c }));
    for (const c of cops) {
      const dx = me.x - c.p.x;
      const dy = me.y - c.p.y;
      c.h = Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? "E" : "W") : dy > 0 ? "S" : "N";
      drawCar(c.p.x, c.p.y, c.h, "cop", now);
    }
    const mx = me.x * T + T / 2;
    const my = me.y * T + T / 2;
    const moving = anim.moved && now - anim.at < anim.dur + 60;
    if (driving && moving && !STILL) {
      const d = DIRS[g.player.h];
      ctx.strokeStyle = "rgba(255, 244, 224, 0.85)";
      ctx.lineWidth = 2;
      for (const off of [-6, 0, 6]) {
        const len = 12 + hash(Math.floor(now / 60), off, 1) * 18;
        ctx.beginPath();
        ctx.moveTo(mx - d[0] * 17 + d[1] * off, my - d[1] * 17 + d[0] * off);
        ctx.lineTo(mx - d[0] * (17 + len) + d[1] * off, my - d[1] * (17 + len) + d[0] * off);
        ctx.stroke();
      }
    }
    drawCar(me.x, me.y, g.player.h, "kai", now);
    if (g.stage === "grab" && g.hold > 0) plate("Grabbing " + g.hold, mx, my - 30);

    const t = STILL ? 0 : now / 1000;
    for (const [tex, speed, alpha] of [[fogA, 9, 0.75], [fogB, 17, 0.55]]) {
      const offx = (t * speed) % tex.width;
      ctx.globalAlpha = alpha * (0.5 + g.tod * 0.09);
      ctx.drawImage(tex, offx - tex.width, 0);
      ctx.drawImage(tex, offx, 0);
    }
    ctx.globalAlpha = 1;

    for (const p of g.pois) {
      const px = p.x * T + T / 2;
      const py = p.y * T + T / 2;
      const target = driving && g.objective && g.objective.x === p.x && g.objective.y === p.y;
      if (target) continue;
      if (p.kind === "garage") { pin(px, py, "#ffd93d", "G", now); plate("Garage", px, py + 8); }
      else if (p.kind === "respray") { pin(px, py, "#ff4d8d", "P", now); plate("Fresh Coat", px, py + 8); }
      else if (p.kind === "site" && !p.done) pin(px, py, "#fff4e0", "$", now);
    }
    if (driving && g.objective && g.stage !== "grab") pin(g.objective.x * T + T / 2, g.objective.y * T + T / 2, "#3de0e0", "!", now, true);

    ctx.globalCompositeOperation = "lighter";
    for (const c of cops) {
      const cx = c.p.x * T + T / 2;
      const cy = c.p.y * T + T / 2;
      const on = STILL ? 0.5 : Math.floor(now / 160) % 2;
      glow(cx, cy, 58, [255, 75, 62], on ? 0.5 : 0.12);
      glow(cx, cy, 58, [76, 141, 255], on ? 0.12 : 0.5);
    }
    beam(mx, my, g.player.h, 92, 30, 0.34);
    ctx.globalCompositeOperation = "source-over";
  }

  if (menu) {
    const t = STILL ? 0 : now / 1000;
    for (const [tex, speed, alpha] of [[fogA, 9, 0.6], [fogB, 17, 0.45]]) {
      const offx = (t * speed) % tex.width;
      ctx.globalAlpha = alpha;
      ctx.drawImage(tex, offx - tex.width, 0);
      ctx.drawImage(tex, offx, 0);
    }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "lighter";
    for (const car of traffic) beam((car.x + DIRS[car.d][0] * car.p) * T + T / 2, (car.y + DIRS[car.d][1] * car.p) * T + T / 2, car.d, 70, 22, 0.22);
    ctx.globalCompositeOperation = "source-over";
  }

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (driving && g.wanted > 0) {
    focusLines(now, g.wanted);
    const on = STILL ? 0 : Math.floor(now / 380) % 2;
    const edge = ctx.createRadialGradient(canvas.width / 2, canvas.height / 2, canvas.height * 0.35, canvas.width / 2, canvas.height / 2, Math.hypot(canvas.width, canvas.height) / 2);
    edge.addColorStop(0, "rgba(0, 0, 0, 0)");
    edge.addColorStop(1, on ? "rgba(255, 75, 62, 0.3)" : "rgba(76, 141, 255, 0.3)");
    ctx.fillStyle = edge;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
}

function pathLength(grid, from, to) {
  const key = (x, y) => y * GW + x;
  const seenTiles = new Map([[key(from.x, from.y), 0]]);
  const queue = [[from.x, from.y]];
  while (queue.length) {
    const [x, y] = queue.shift();
    const d = seenTiles.get(key(x, y));
    if (x === to.x && y === to.y) return d;
    for (const [dx, dy] of Object.values(DIRS)) {
      const nx = x + dx;
      const ny = y + dy;
      if (isRoad(grid, nx, ny) && !seenTiles.has(key(nx, ny))) {
        seenTiles.set(key(nx, ny), d + 1);
        queue.push([nx, ny]);
      }
    }
  }
  return null;
}

function goalName(g) {
  const label = g.objective.label;
  if (g.stage === "grab") return "Grab the goods";
  if (g.stage === "escape") return "Back to the Garage";
  if (g.stage === "to_pickup") return "Pick up the package";
  if (g.stage === "to_drop") return "Drop the package";
  return label;
}

function hud(s) {
  const g = s.game;
  const d = s.driver;
  const r = s.radio;
  const driving = s.stage === "drive";
  const mood = g.wanted >= 3 ? "nervous" : g.wanted > 0 ? "angry" : g.loot > 0 ? "happy" : "smirk";
  set("pilot-face", bust("Kai", driving ? mood : "neutral", "head"));
  $("pilot").classList.toggle("thinking", !!s.thinking);
  const auto = d.label === "Autopilot";
  $("pilot-model").textContent = auto ? "Autopilot driving" : short(d.label) + " driving";
  $("pilot-model").style.color = auto ? "var(--yellow)" : "";
  $("pilot-stats").textContent = auto
    ? d.note || "The built-in autopilot is driving"
    : "on " + PLATFORM + (s.thinking ? ", thinking " + (s.thinking.elapsed_ms / 1000).toFixed(1) + " s" : d.calls ? ", " + d.calls + " calls, " + (d.avg_ms / 1000).toFixed(1) + " s each" : "");
  const thought = driving && r && r.what === "drive" ? r.thought : "";
  $("bubble").classList.toggle("hidden", !thought);
  if (thought && $("bubble-text").textContent !== thought) $("bubble-text").textContent = thought;

  const goal = $("goal");
  goal.classList.toggle("hidden", !(driving && g.objective));
  if (driving && g.objective) {
    $("goal-name").textContent = goalName(g);
    const steps = g.stage === "grab" ? null : pathLength(g.grid, g.player, g.objective);
    $("goal-dist").textContent = g.stage === "grab" ? g.hold + " to go" : steps ? (steps / 10).toFixed(1) + " mi" : "here";
    const dx = g.objective.x - g.player.x;
    const dy = g.objective.y - g.player.y;
    $("goal-arrow").style.visibility = g.stage === "grab" || (!dx && !dy) ? "hidden" : "visible";
    $("goal-arrow").style.transform = `rotate(${Math.round((Math.atan2(dx, -dy) * 180) / Math.PI / 45) * 45}deg)`;
  }

  $("cash").textContent = money(g.cash);
  $("loot").classList.toggle("hidden", !g.loot);
  $("loot").textContent = "+" + money(g.loot) + " in the car";
  const heat = $("heat");
  [...heat.children].forEach((el, i) => el.classList.toggle("on", i < g.wanted));
  heat.classList.toggle("live", g.wanted > 0);
  heat.setAttribute("aria-label", `Heat ${g.wanted} of 5`);

  set("party", g.crew.map((c) => {
    const rides = s.history.filter((h) => h.kind === "heist" && h.crew === c.name);
    const dots = rides.map((h) => `<i class="${h.ambushed ? "amb" : ""}" title="${esc(h.job)}: ${h.ambushed ? "cops were waiting" : "clean"}"></i>`).join("");
    const cls = c.status === "cut" ? "cut" : c.on_job ? "on" : "";
    const face = c.status === "cut" ? "angry" : c.on_job ? (g.ambushed ? "nervous" : "smirk") : "neutral";
    return `<li class="${cls}"><div class="chip">${bust(c.name, face, "head")}</div><b>${c.name}</b><div class="dots">${dots}</div></li>`;
  }).join(""));

  const fresh = g.log.filter((l) => g.t - l.t < 16).slice(-2);
  set("feed", driving ? fresh.map((l) => `<p>${esc(l.text)}</p>`).join("") : "");

  const strikes = $("strikes");
  [...strikes.children].forEach((el, i) => el.classList.toggle("on", i < g.busts));
  strikes.setAttribute("aria-label", `Strikes ${g.busts} of 3`);
  $("jobno").textContent = g.job.index < 0 ? "" : `Job ${g.job.index + 1}/${g.job.total}`;
  const left = driving ? g.ticks_left / g.ticks_total : 1;
  $("window").style.transform = `scaleX(${clamp(left, 0, 1)})`;
  $("window").parentElement.classList.toggle("low", left < 0.25);
  $("pause").textContent = s.paused ? "Play" : "Pause";
  $("speed").textContent = s.speed + "×";
}

function talk() {
  const s = state;
  const box = $("talk");
  if (!s || document.body.dataset.stage !== "scene" || !s.scene) {
    box.classList.add("hidden");
    return;
  }
  const line = s.scene.line;
  const key = line.who + "|" + line.text;
  if (key !== seen.talk) {
    seen.talk = key;
    seen.talkAt = performance.now();
    $("talk-who").textContent = line.who;
    $("talk-who").style.background = (CAST[line.who] || CAST.Kai).tone;
    $("talk-who").style.color = INK;
    box.classList.toggle("right", line.who === "Kai");
    const faceKey = line.who + line.mood;
    if (faceKey !== seen.face) {
      seen.face = faceKey;
      $("talk-bust").innerHTML = bust(line.who, line.mood, "full");
      $("talk-bust").style.animation = "none";
      void $("talk-bust").offsetWidth;
      $("talk-bust").style.animation = "";
    }
  }
  box.classList.remove("hidden");
  const chars = STILL ? line.text.length : Math.floor(((performance.now() - seen.talkAt) / 1000) * 60 * (s.speed || 1));
  const shown = line.text.slice(0, chars);
  if ($("talk-text").textContent !== shown) $("talk-text").textContent = shown;
}

function select(s) {
  const box = $("select");
  const pr = s.prompt;
  if (!pr || (s.stage !== "crew" && s.stage !== "accuse")) {
    box.classList.add("hidden");
    seen.select = "";
    return;
  }
  const picked = !s.thinking && s.radio && s.radio.what === pr.kind ? s.radio.choice : null;
  const key = [pr.kind, pr.options.map((o) => o.name).join(), picked, !!s.thinking].join("|");
  if (key !== seen.select) {
    seen.select = key;
    const crew = pr.kind === "crew";
    const cards = pr.options.map((o) => {
      const rides = (pr.history || []).filter((h) => h.crew === o.name);
      const place = (h) => (s.jobs.find((j) => j.name === h.job) || { place: h.job }).place;
      const rap = crew ? "" : `<ul class="rap">${rides.length ? rides.map((h) => `<li class="${h.ambushed ? "amb" : ""}"><i></i>${esc(place(h))}: ${h.ambushed ? "cops were waiting" : "clean"}</li>`).join("") : '<li class="none">Has not ridden yet</li>'}</ul>`;
      const hit = picked === o.name;
      const face = hit ? (crew ? "happy" : "angry") : crew ? "smirk" : rides.some((h) => h.ambushed) ? "nervous" : "neutral";
      return `<div class="card ${hit ? "picked" : ""} ${hit && !crew ? "out" : ""}" data-name="${o.name}"><div class="art">${bust(o.name, face, "card")}</div>${hit ? `<span class="tag">${crew ? "Riding" : "Cut loose"}</span>` : ""}<h3>${o.name}</h3><p class="role">${o.role}</p><p class="perk">${esc(o.perk)}</p>${crew ? `<p class="said">“${esc(o.pitch)}”</p>` : rap}</div>`;
    }).join("");
    const who = isModel(s.driver) ? esc(driverName(s.driver)) : "The autopilot";
    let verdict = "";
    if (s.thinking) verdict = `<b>${who}</b> is choosing <span data-clock></span>`;
    else if (picked) verdict = `<b>${who}</b> ${picked === "nobody" ? "keeps everyone." : crew ? "takes " + picked + "." : "cuts " + picked + "."}${s.radio.thought ? `<q>${esc(s.radio.thought)}</q>` : ""}`;
    box.innerHTML = `<h2 class="pop">${crew ? "Pick a partner" : "Who is the rat?"}</h2><p class="brief">${crew ? esc(pr.job) + ". One of these four is talking to the police." : "Cut the informant and the fixer pays $100,000. Cut a loyal one and their perk is gone for good."}</p><div class="cards">${cards}</div><p class="verdict">${verdict}</p>`;
    box.classList.toggle("decided", !!picked);
  }
  box.classList.remove("hidden");
}

function selectTick() {
  const s = state;
  const box = $("select");
  if (!s || box.classList.contains("hidden")) return;
  const cards = [...box.querySelectorAll(".card")];
  const hop = s.thinking && !STILL ? Math.floor(performance.now() / 230) % cards.length : -1;
  cards.forEach((el, i) => el.classList.toggle("cursor", i === hop));
  const clock = box.querySelector("[data-clock]");
  if (clock && s.thinking) clock.textContent = (s.thinking.elapsed_ms / 1000).toFixed(1) + " s";
}

function finale(s) {
  const box = $("finale");
  if (s.stage !== "ending") {
    box.classList.add("hidden");
    seen.finale = "";
    return;
  }
  const g = s.game;
  const key = s.title + g.cash;
  if (key !== seen.finale) {
    seen.finale = key;
    const caught = g.crew.some((c) => c.name === s.informant && c.status === "cut");
    const results = s.jobs.map((j) => {
      const h = s.history.find((x) => x.job_id === j.id);
      const name = j.kind === "courier" ? "Courier run" : j.place;
      if (!h) return `<li class="lost"><b>${esc(name)}</b>Never started</li>`;
      const out = h.outcome === "success" ? money(h.payout) : h.outcome === "busted" ? "<em>Caught</em>" : "<em>Too late</em>";
      return `<li class="${h.outcome === "success" ? "" : "lost"}"><b>${esc(name)}</b>${out}${h.crew ? " with " + h.crew : ""}${h.ambushed ? ", <em>ambushed</em>" : ""}</li>`;
    }).join("");
    const d = s.driver;
    box.innerHTML = `<div class="finale-inner"><div class="grade">${GRADES[s.title] || "?"}</div><div><h2 class="pop">${esc(s.title || "")}</h2><p class="take">Final take <b>${money(g.cash)}</b>, ${g.busts} of 3 strikes. Driven by ${isModel(d) ? `<b>${esc(driverName(d))}</b>` : "the autopilot"}.</p></div><div class="mole-line"><div class="chip">${bust(s.informant, caught ? "nervous" : "smirk", "head")}</div><span>${esc(s.informant)} was the informant. ${caught ? "Kai cut them loose in time." : "Nobody caught it."}</span></div><ul class="results">${results}</ul><div class="row"><button class="go" id="again" type="button">Run it again</button><button class="go quiet" id="change" type="button">Change driver</button>${d.calls ? `<span class="calls">${d.calls} calls to ${esc(driverName(d))}, ${(d.avg_ms / 1000).toFixed(1)} s average, ${d.tokens.toLocaleString("en-US")} tokens</span>` : ""}</div></div>`;
    $("again").onclick = () => startGame(settings);
    $("change").onclick = openMenu;
  }
  box.classList.remove("hidden");
}

function stamp(text, kind) {
  const el = $("stamp");
  $("stamp-text").textContent = text;
  el.className = "stamp " + kind;
  void el.offsetWidth;
  el.classList.add("show");
}

function stamps(s) {
  const g = s.game;
  if (seen.ready) {
    if (g.busts > seen.busts) { stamp("Caught!!", "bad"); shake = 26; }
    else if (g.ambushed && !seen.ambushed) { stamp("Ambush!", "bad"); shake = 14; }
    else if (s.history.length > seen.jobs) {
      const h = s.history[s.history.length - 1];
      if (h.outcome === "success") stamp("+" + money(h.payout), "good");
      else if (h.outcome === "timeout") stamp("Too late", "bad");
    }
  }
  seen.ready = true;
  seen.busts = g.busts;
  seen.ambushed = g.ambushed;
  seen.jobs = s.history.length;
}

function keyline(s) {
  const k = s.key || { status: "missing" };
  const fix = window.SERVER_BACKEND
    ? "Put <code>CRUSOE_API_KEY=your key</code> in <code>sanfran-auto/.env</code> and this line turns green. Until then the built-in autopilot drives."
    : "Set <code>CRUSOE_API_KEY</code> in this deployment's environment variables and redeploy. Until then the built-in autopilot drives.";
  const lines = {
    ok: '<b class="ok">Powered by ' + PLATFORM + ".</b> " + esc(short($("model").value || s.default_model)) + " is ready to drive.",
    checking: '<b class="no">Checking the Crusoe key.</b>',
    rejected: '<b class="no">Crusoe rejected the API key.</b> ' + fix,
    error: '<b class="no">Could not reach Crusoe (' + esc(k.detail || "") + ").</b> The autopilot takes over if calls keep failing.",
    missing: '<b class="no">No Crusoe API key found.</b> ' + fix,
  };
  set("keyline", lines[k.status] || lines.missing);
}

function setup(s) {
  if ($("effort").childElementCount) return;
  for (const e of s.efforts) {
    const o = document.createElement("option");
    o.value = e;
    o.textContent = e;
    o.selected = e === "low";
    $("effort").appendChild(o);
  }
  $("model").value = s.default_model;
}

function startGame(next) {
  settings = next;
  menuOpen = false;
  seen = { ready: false, busts: 0, ambushed: false, jobs: 0, talk: "", talkAt: 0, face: "", select: "", finale: "" };
  anim = { t: -1, at: 0, from: {}, to: {}, dur: 260, moved: false };
  api("/api/new", next).then(poll);
}

function openMenu() {
  menuOpen = true;
  $("finale").classList.add("hidden");
  $("select").classList.add("hidden");
  api("/api/quit", {}).then(poll);
}

function poll() {
  return api("/api/state")
    .then((s) => {
      state = s;
      setup(s);
      keyline(s);
      $("code-wrap").classList.toggle("hidden", !(s.key && s.key.locked));
      set("powered", `Powered by <b>${esc(short($("model").value || s.default_model))}</b> on <b>${PLATFORM}</b>`);
      const live = isModel(s.driver);
      $("brand").classList.toggle("off", !!s.driver && !live);
      set("brand", !s.driver || live ? `Powered by <b>${esc(short((s.driver && s.driver.label) || s.default_model))}</b> on <b>${PLATFORM}</b>` : `<b>Autopilot driving.</b> Add a Crusoe key to put ${esc(short(s.default_model))} at the wheel.`);
      if (menuOpen === null) menuOpen = s.stage === "menu";
      const stage = menuOpen || s.stage === "menu" ? "menu" : s.stage;
      document.body.dataset.stage = stage;
      $("title").classList.toggle("hidden", stage !== "menu");
      if (stage === "menu") return;
      track(s.game);
      hud(s);
      select(s);
      finale(s);
      stamps(s);
    })
    .catch(() => {});
}

$("title").addEventListener("submit", (e) => {
  e.preventDefault();
  const seed = $("seed").value.trim();
  startGame({ mode: "ai", model: $("model").value.trim(), effort: $("effort").value, seed: seed || null, speed: 1, code: $("code").value });
});
$("quit").onclick = openMenu;
$("pause").onclick = () => state && api("/api/control", { paused: !state.paused });
$("speed").onclick = () => {
  if (!state || !state.speeds) return;
  const i = state.speeds.indexOf(Number(state.speed));
  api("/api/control", { speed: state.speeds[(i + 1) % state.speeds.length] });
};
$("talk").onclick = () => api("/api/input", { type: "continue" });

window.addEventListener("keydown", (e) => {
  if (!state || document.body.dataset.stage === "menu") return;
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === "p" || e.key === "P") api("/api/control", { paused: !state.paused });
  if (document.body.dataset.stage === "scene" && (e.key === " " || e.key === "Enter")) {
    e.preventDefault();
    api("/api/input", { type: "continue" });
  }
});
window.addEventListener("resize", resize);

resize();
setInterval(poll, 80);
setInterval(() => {
  talk();
  selectTick();
}, 30);
poll();
requestAnimationFrame(frame);
