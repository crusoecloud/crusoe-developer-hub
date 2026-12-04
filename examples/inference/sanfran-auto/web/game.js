(() => {
  "use strict";

  const W = 30;
  const H = 18;
  const ROAD_ROWS = [3, 6, 9, 12, 15];
  const ROAD_COLS = [1, 5, 9, 13, 17, 21, 23];
  const DIRS = { N: [0, -1], S: [0, 1], E: [1, 0], W: [-1, 0] };
  const MAX_JOB_TICKS = 150;
  const RESPRAY_COST = 20000;
  const COP_SPEED = { 1: 0.4, 2: 0.48, 3: 0.55, 4: 0.62, 5: 0.68 };
  const GARAGE = [1, 15];
  const RESPRAY = [9, 15];
  const HANGOUT = [5, 12];
  const DEFAULT_MODEL = "zai-org/GLM-5.4";
  const EFFORTS = ["default", "none", "low", "medium", "high", "max"];
  const SPEEDS = [0.5, 1, 2, 4];
  const BASE_TICK_MS = 260;
  const MAX_PLAN = 5;
  const MAX_CALLS_PER_JOB = 40;

  const JOBS = [
    { id: "courier", kind: "courier", name: "Courier run", place: "Sundial Park", pickup: [13, 9], drop: [5, 3], payout: 15000, heat: 0, hold: 0 },
    { id: "glint", kind: "heist", name: "Glint & Co. smash and grab", place: "Glint & Co.", site: [9, 6], payout: 60000, heat: 2, hold: 3 },
    { id: "bayline", kind: "heist", name: "Bayline Savings vault", place: "Bayline Savings", site: [17, 3], payout: 150000, heat: 3, hold: 3 },
    { id: "depot", kind: "heist", name: "Pier 9 depot lift", place: "Pier 9 Depot", site: [26, 6], payout: 220000, heat: 3, hold: 3 },
    { id: "gallery", kind: "heist", name: "Neon Row gallery swap", place: "Neon Row Gallery", site: [21, 12], payout: 320000, heat: 4, hold: 3 },
    { id: "tide", kind: "heist", name: "Lucky Tide casino score", place: "Lucky Tide Casino", site: [28, 10], payout: 600000, heat: 5, hold: 4 },
  ];

  const CREW = {
    Mika: { role: "Hacker", perk: "Scrambles police dispatch: one less wanted level and cops start farther away." },
    Bruno: { role: "Muscle", perk: "Cracks the site fast: the grab takes 1 tick instead of 3 or 4." },
    Lola: { role: "Inside woman", perk: "Knows where the good stuff is: 30 percent more payout." },
    Jet: { role: "Second driver", perk: "Tunes the car: 3 nitro boosts that move 2 tiles in one tick." },
  };

  const key = (x, y) => y * W + x;
  const same = (a, b) => a[0] === b[0] && a[1] === b[1];
  const cash = (n) => Math.round(n).toLocaleString("en-US");
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));

  function buildGrid() {
    const grid = [];
    for (let y = 0; y < H; y++) {
      const row = [];
      for (let x = 0; x < W; x++) {
        let ch = "B";
        if (y <= 1 || x >= 24) ch = "~";
        else if (y === 2) ch = "S";
        else if (x >= 14 && x <= 22 && y >= 4 && y <= 8) ch = "D";
        else if (x >= 18 && x <= 22 && y >= 10 && y <= 14) ch = "N";
        else if (x >= 14 && x <= 22 && y >= 13) ch = "K";
        else if (x >= 2 && x <= 12 && y >= 7 && y <= 11) ch = "H";
        row.push(ch);
      }
      grid.push(row);
    }
    for (const y of ROAD_ROWS) for (let x = 1; x < 24; x++) grid[y][x] = ".";
    for (const x of ROAD_COLS) for (let y = 3; y < 16; y++) grid[y][x] = ".";
    for (let x = 2; x < 5; x++) for (const y of [4, 5]) grid[y][x] = "P";
    for (let x = 10; x < 13; x++) for (const y of [10, 11]) grid[y][x] = "P";
    for (let x = 24; x < 27; x++) {
      grid[6][x] = ":";
      grid[7][x] = ":";
    }
    grid[7][23] = ".";
    for (let x = 24; x < 27; x++) {
      grid[12][x] = "=";
      grid[13][x] = "=";
    }
    for (let x = 27; x < 30; x++) for (let y = 9; y < 15; y++) grid[y][x] = "N";
    for (let y = 10; y < 14; y++) grid[y][28] = ".";
    grid[12][27] = ".";
    grid[13][27] = ".";
    for (let x = 24; x < 28; x++) grid[10][x] = "=";
    return grid.map((row) => row.join(""));
  }

  const GRID = buildGrid();
  const isRoad = (x, y) => x >= 0 && x < W && y >= 0 && y < H && ".:=".includes(GRID[y][x]);
  const ROADS = [];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (isRoad(x, y)) ROADS.push([x, y]);
  const NEIGH = new Map();
  for (const [x, y] of ROADS) NEIGH.set(key(x, y), Object.values(DIRS).map(([dx, dy]) => [x + dx, y + dy]).filter(([nx, ny]) => isRoad(nx, ny)));
  const near = (p) => NEIGH.get(key(p[0], p[1])) || [];
  const at = (field, p, fallback = 99) => (field.has(key(p[0], p[1])) ? field.get(key(p[0], p[1])) : fallback);

  function bfs(src) {
    const dist = new Map([[key(src[0], src[1]), 0]]);
    const queue = [src];
    for (let i = 0; i < queue.length; i++) {
      const cur = queue[i];
      const d = dist.get(key(cur[0], cur[1]));
      for (const nxt of near(cur)) {
        const k = key(nxt[0], nxt[1]);
        if (!dist.has(k)) {
          dist.set(k, d + 1);
          queue.push(nxt);
        }
      }
    }
    return dist;
  }

  function makeRng(seed) {
    let a = (Math.imul((seed >>> 0) ^ 0x9e3779b9, 2654435761) ^ (seed >>> 13)) >>> 0;
    const random = () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    for (let i = 0; i < 4; i++) random();
    return { random, choice: (list) => list[Math.floor(random() * list.length)] };
  }

  class Game {
    constructor(seed) {
      this.seed = seed === null || seed === undefined || Number.isNaN(seed) ? Math.floor(Math.random() * 2147483647) : seed;
      this.rng = makeRng(this.seed);
      this.tick = 0;
      this.cash = 0;
      this.loot = 0;
      this.wanted = 0;
      this.busts = 0;
      this.player = GARAGE.slice();
      this.heading = "E";
      this.cops = [];
      this.copSeq = 0;
      this.phase = "scene";
      this.jobIndex = -1;
      this.job = null;
      this.stage = null;
      this.objective = null;
      this.hold = 0;
      this.onJob = null;
      this.nitro = 0;
      this.calm = 0;
      this.jobTicks = 0;
      this.ambushed = false;
      this.crew = Object.fromEntries(Object.keys(CREW).map((n) => [n, "in"]));
      this.informant = this.rng.choice(Object.keys(CREW));
      this.informantExposed = false;
      this.history = [];
      this.log = [];
      this.lastResult = null;
      this.over = false;
      this.distCache = new Map();
    }

    distFrom(src) {
      const k = key(src[0], src[1]);
      if (!this.distCache.has(k)) this.distCache.set(k, bfs(src));
      return this.distCache.get(k);
    }

    say(text) {
      this.log.push({ t: this.tick, text });
      this.log = this.log.slice(-40);
    }

    availableCrew() {
      return Object.keys(this.crew).filter((n) => this.crew[n] === "in");
    }

    startJob(index, crew) {
      this.jobIndex = index;
      this.job = JOBS[index];
      this.onJob = crew && this.availableCrew().includes(crew) ? crew : null;
      this.phase = "drive";
      this.jobTicks = 0;
      this.loot = 0;
      this.wanted = 0;
      this.cops = [];
      this.calm = 0;
      this.ambushed = false;
      this.player = GARAGE.slice();
      this.heading = "E";
      this.nitro = this.onJob === "Jet" ? 3 : 0;
      this.lastResult = null;
      if (this.job.kind === "courier") {
        this.stage = "to_pickup";
        this.objective = { x: this.job.pickup[0], y: this.job.pickup[1], label: "Pick up the package" };
      } else {
        this.stage = "to_site";
        this.objective = { x: this.job.site[0], y: this.job.site[1], label: this.job.place };
      }
      this.say("Job started: " + this.job.name + ".");
    }

    nearestCop(pos) {
      if (!this.cops.length) return null;
      const dist = this.distFrom(pos || this.player);
      return Math.min(...this.cops.map((c) => at(dist, [c.x, c.y])));
    }

    copAt(pos) {
      return this.cops.some((c) => c.x === pos[0] && c.y === pos[1]);
    }

    legalMoves() {
      return Object.keys(DIRS).filter((n) => isRoad(this.player[0] + DIRS[n][0], this.player[1] + DIRS[n][1]));
    }

    spawnCop(lo, hi) {
      const dist = this.distFrom(this.player);
      const taken = new Set(this.cops.map((c) => key(c.x, c.y)));
      const pick = (test) => ROADS.filter((p) => dist.has(key(p[0], p[1])) && test(dist.get(key(p[0], p[1]))) && !taken.has(key(p[0], p[1])));
      let spots = pick((d) => d >= lo && d <= hi);
      if (!spots.length) spots = pick((d) => d >= lo);
      if (!spots.length) return;
      spots.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const [x, y] = this.rng.choice(spots);
      this.copSeq += 1;
      this.cops.push({ id: this.copSeq, x, y });
    }

    syncCops() {
      const [lo, hi] = this.onJob === "Mika" ? [13, 18] : [9, 14];
      while (this.cops.length < this.wanted) {
        const before = this.cops.length;
        this.spawnCop(lo, hi);
        if (this.cops.length === before) break;
      }
      while (this.cops.length > this.wanted) {
        const dist = this.distFrom(this.player);
        let far = this.cops[0];
        for (const c of this.cops) if (at(dist, [c.x, c.y], 0) > at(dist, [far.x, far.y], 0)) far = c;
        this.cops.splice(this.cops.indexOf(far), 1);
      }
    }

    movePlayer(action, nitro) {
      if (!DIRS[action]) return;
      const [dx, dy] = DIRS[action];
      let [px, py] = this.player;
      let steps = 1;
      if (nitro && this.nitro > 0) {
        steps = 2;
        this.nitro -= 1;
      }
      for (let i = 0; i < steps; i++) {
        if (!isRoad(px + dx, py + dy)) break;
        px += dx;
        py += dy;
        this.heading = action;
        if (this.copAt([px, py])) break;
      }
      this.player = [px, py];
    }

    moveCops() {
      if (!this.cops.length) return;
      const speed = COP_SPEED[this.wanted] || 0.45;
      const toPlayer = this.distFrom(this.player);
      let ahead = this.player;
      const [dx, dy] = DIRS[this.heading];
      for (let i = 0; i < 3; i++) {
        if (!isRoad(ahead[0] + dx, ahead[1] + dy)) break;
        ahead = [ahead[0] + dx, ahead[1] + dy];
      }
      const toAhead = this.distFrom(ahead);
      this.cops.forEach((cop, index) => {
        if (this.rng.random() > speed) return;
        const pos = [cop.x, cop.y];
        if (same(pos, this.player)) return;
        let field = toPlayer;
        if (index % 2 === 1 && at(toPlayer, pos) > 4) field = toAhead;
        const taken = new Set(this.cops.filter((c) => c !== cop).map((c) => key(c.x, c.y)));
        const options = near(pos).filter((n) => !taken.has(key(n[0], n[1])));
        if (!options.length) return;
        const best = Math.min(...options.map((n) => at(field, n)));
        const picks = options.filter((n) => at(field, n) === best).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
        const next = this.rng.choice(picks);
        cop.x = next[0];
        cop.y = next[1];
      });
    }

    coolDown() {
      if (this.wanted === 0) return;
      const closest = this.nearestCop();
      if (closest === null || closest > 6) this.calm += 1;
      else this.calm = 0;
      if (this.calm >= 5) {
        this.calm = 0;
        this.wanted -= 1;
        if (this.wanted === 0) {
          this.cops = [];
          this.say("Lost them. Wanted level cleared.");
        } else {
          this.say("Shook one off. Wanted level " + this.wanted + ".");
        }
      }
    }

    finish(outcome, payout = 0) {
      this.lastResult = { job: this.job.name, job_id: this.job.id, kind: this.job.kind, crew: this.onJob, ambushed: this.ambushed, outcome, payout };
      this.history.push(this.lastResult);
      this.phase = "debrief";
      this.stage = null;
      this.objective = null;
      this.cops = [];
      this.wanted = 0;
      this.loot = 0;
      this.hold = 0;
    }

    bust() {
      this.busts += 1;
      const fine = Math.floor(this.cash / 10);
      this.cash -= fine;
      this.say("Busted. The loot is gone and the lawyer took $" + cash(fine) + ".");
      this.finish("busted");
      this.player = GARAGE.slice();
      if (this.busts >= 3) this.over = true;
    }

    arriveSite() {
      this.stage = "grab";
      this.hold = this.onJob === "Bruno" ? 1 : this.job.hold;
      let chance = 0.08;
      if (this.onJob && this.onJob === this.informant && !this.informantExposed) chance = 0.9;
      if (this.rng.random() < chance) {
        this.ambushed = true;
        this.wanted = 2;
        this.spawnCop(3, 4);
        this.spawnCop(5, 8);
        this.say("Sirens already. The cops were waiting near " + this.job.place + ".");
      } else {
        this.say("On site at " + this.job.place + ". Grabbing the goods.");
      }
      this.objective = { x: this.player[0], y: this.player[1], label: "Hold position: grabbing" };
    }

    finishGrab() {
      let payout = this.job.payout;
      if (this.onJob === "Lola") payout = Math.floor(payout * 1.3);
      this.loot = payout;
      let heat = this.job.heat;
      if (this.onJob === "Mika") heat = Math.max(1, heat - 1);
      if (this.ambushed) heat += 1;
      this.wanted = Math.max(this.wanted, Math.min(5, heat));
      this.calm = 0;
      this.stage = "escape";
      this.objective = { x: GARAGE[0], y: GARAGE[1], label: "Bank the loot at the Garage" };
      this.say("Got $" + cash(payout) + ". Alarm tripped: wanted level " + this.wanted + ".");
    }

    checkObjective() {
      if (this.stage === "to_pickup" && same(this.player, this.job.pickup)) {
        this.stage = "to_drop";
        this.objective = { x: this.job.drop[0], y: this.job.drop[1], label: "Drop the package" };
        this.say("Package on board.");
      } else if (this.stage === "to_drop" && same(this.player, this.job.drop)) {
        this.cash += this.job.payout;
        this.say("Delivered. $" + cash(this.job.payout) + " in hand.");
        this.finish("success", this.job.payout);
      } else if (this.stage === "to_site" && same(this.player, this.job.site)) {
        this.arriveSite();
      } else if (this.stage === "escape" && same(this.player, GARAGE)) {
        const closest = this.nearestCop();
        if (closest === null || closest > 2) {
          this.cash += this.loot;
          const payout = this.loot;
          this.say("Garage door down. $" + cash(payout) + " banked.");
          this.finish("success", payout);
        } else if (!this.log.length || !this.log[this.log.length - 1].text.includes("too hot")) {
          this.say("Cops on the bumper: too hot to pull into the Garage.");
        }
      }
    }

    respray() {
      if (!same(this.player, RESPRAY) || this.wanted === 0 || this.cash < RESPRAY_COST) return false;
      const closest = this.nearestCop();
      if (closest !== null && closest <= 2) {
        this.say("Fresh Coat won't open the bay with cops this close.");
        return false;
      }
      this.cash -= RESPRAY_COST;
      this.wanted = 0;
      this.cops = [];
      this.calm = 0;
      this.say("New paint, new plates. Wanted level cleared for $" + cash(RESPRAY_COST) + ".");
      return true;
    }

    step(action = "WAIT", nitro = false) {
      if (this.phase !== "drive") return;
      this.tick += 1;
      this.jobTicks += 1;
      if (this.stage === "grab") {
        this.hold -= 1;
        if (this.hold <= 0) this.finishGrab();
      } else if (action === "RESPRAY") {
        this.respray();
      } else {
        this.movePlayer(action, nitro);
        if (this.copAt(this.player)) {
          this.bust();
          return;
        }
        this.checkObjective();
      }
      if (this.phase !== "drive") return;
      this.moveCops();
      if (this.copAt(this.player)) {
        this.bust();
        return;
      }
      this.coolDown();
      this.syncCops();
      if (this.jobTicks >= MAX_JOB_TICKS) {
        this.say("The window closed. Job abandoned.");
        this.finish("timeout");
      }
    }

    accuse(name) {
      if (!this.availableCrew().includes(name)) return null;
      this.crew[name] = "cut";
      if (name === this.informant) {
        this.informantExposed = true;
        this.cash += 100000;
        this.say(name + " was the informant. The fixer sold the wire back for $100,000.");
        return true;
      }
      this.say(name + " was loyal and walked out for good.");
      return false;
    }

    asciiMap() {
      const rows = GRID.map((r) => r.split(""));
      rows[GARAGE[1]][GARAGE[0]] = "G";
      rows[RESPRAY[1]][RESPRAY[0]] = "R";
      if (this.objective) rows[this.objective.y][this.objective.x] = "X";
      for (const c of this.cops) rows[c.y][c.x] = "c";
      rows[this.player[1]][this.player[0]] = "@";
      return rows.map((r) => r.join("")).join("\n");
    }

    observe() {
      const target = this.objective ? [this.objective.x, this.objective.y] : this.player;
      const toTarget = this.distFrom(target);
      const [px, py] = this.player;
      const options = this.legalMoves().map((name) => {
        const nxt = [px + DIRS[name][0], py + DIRS[name][1]];
        return { move: name, to_objective: at(toTarget, nxt), nearest_cop: this.nearestCop(nxt), exits: near(nxt).length };
      });
      const me = this.distFrom(this.player);
      return {
        tick: this.tick,
        job: this.job ? this.job.name : null,
        stage: this.stage,
        position: { x: px, y: py, heading: this.heading },
        objective: this.objective ? { ...this.objective, distance: at(toTarget, this.player) } : null,
        wanted: this.wanted,
        cops: this.cops.map((c) => ({ x: c.x, y: c.y, distance: at(me, [c.x, c.y]) })),
        cash: this.cash,
        loot: this.loot,
        nitro: this.nitro,
        crew_on_job: this.onJob,
        ticks_left: MAX_JOB_TICKS - this.jobTicks,
        calm_ticks: this.calm,
        respray: { x: RESPRAY[0], y: RESPRAY[1], cost: RESPRAY_COST, distance: at(me, RESPRAY) },
        garage: { x: GARAGE[0], y: GARAGE[1], distance: at(me, GARAGE) },
        moves: options,
      };
    }

    snapshot() {
      const pois = [
        { x: GARAGE[0], y: GARAGE[1], kind: "garage", label: "The Garage" },
        { x: RESPRAY[0], y: RESPRAY[1], kind: "respray", label: "Fresh Coat" },
        { x: HANGOUT[0], y: HANGOUT[1], kind: "hangout", label: "Fog Noodle" },
      ];
      JOBS.forEach((job, index) => {
        if (job.kind !== "heist") return;
        pois.push({ x: job.site[0], y: job.site[1], kind: "site", label: job.place, done: this.history.some((h) => h.job_id === job.id), active: index === this.jobIndex });
      });
      return {
        t: this.tick,
        w: W,
        h: H,
        grid: GRID,
        pois,
        player: { x: this.player[0], y: this.player[1], h: this.heading },
        cops: this.cops.map((c) => ({ ...c })),
        wanted: this.wanted,
        cash: this.cash,
        loot: this.loot,
        busts: this.busts,
        nitro: this.nitro,
        phase: this.phase,
        stage: this.stage,
        hold: this.hold,
        ambushed: this.ambushed,
        ticks_left: MAX_JOB_TICKS - this.jobTicks,
        ticks_total: MAX_JOB_TICKS,
        job: { index: this.jobIndex, total: JOBS.length, name: this.job ? this.job.name : "" },
        objective: this.objective,
        crew: Object.keys(this.crew).map((name) => ({ name, role: CREW[name].role, status: this.crew[name], on_job: name === this.onJob && this.phase === "drive" })),
        tod: Math.max(0, this.jobIndex),
        log: this.log.slice(-6),
        over: this.over,
      };
    }
  }

  const FIXER = "Madame Fog";
  const PLAYER = "Kai";
  const JOB_LINES = {
    glint: "Glint & Co., up on the hill. Glass cases and one sleepy guard. In, a little noise, out.",
    bayline: "Bayline Savings moved its vault day. Downtown towers, long drive home. Bring someone who earns the seat.",
    depot: "Pier 9. One way in, one way out, and the bay on both sides. Don't let them close the pier behind you.",
    gallery: "Neon Row after dark. The gallery hangs a fake at midnight, so we hang ours first. It gets loud fast.",
    tide: "The Lucky Tide. Casino money, island address, two bridges. Every cop in the bay will come. This is the score.",
  };
  const PITCHES = {
    Mika: ["I can make dispatch chase ghosts. One less wanted level on your tail.", "Give me their radio and every cruiser starts a few blocks further back."],
    Bruno: ["Doors open faster when I knock. One tick inside, then we're gone.", "You drive. I carry. Nobody stands around waiting for sirens."],
    Lola: ["I know which drawers matter. Thirty percent more money, same risk.", "The floor manager still texts me. I'll point, you load."],
    Jet: ["I bolted three nitro tanks under your seat. You're welcome.", "Three boosts. Save them for when the mirror turns blue."],
  };
  const DENIALS = {
    Mika: "Check my logs if you want. I was jamming their radio the whole time.",
    Bruno: "I was carrying the bags, Kai. Hard to make a phone call with full hands.",
    Lola: "Sweetheart, if I sold you out I'd have asked for more than they pay.",
    Jet: "I was in the car with you. Think about that before you look at me.",
  };
  const EXITS = {
    Mika: "After everything I patched for you? Find another hacker.",
    Bruno: "Wrong call, boss. Carry your own bags.",
    Lola: "You'll miss me the next time a door is locked from the inside.",
    Jet: "Keep the nitro. You'll need it without me.",
  };
  const line = (who, text, mood = "neutral") => ({ who, text, mood });
  const money = (n) => "$" + cash(n);

  const story = {
    intro: () => [
      line(FIXER, "Kai. The fog owes me a favor tonight and the city is soft. Five jobs, and the last one is the big score.", "smirk"),
      line(FIXER, "You drive. You pick one of my four for each job. And listen: somebody in this room is talking to the police.", "neutral"),
      line(FIXER, "Warm up first. A package needs to cross town. No sirens, no drama.", "happy"),
    ],
    briefing(game, job, options) {
      const lines = [line(FIXER, JOB_LINES[job.id], "neutral")];
      lines.push(line(FIXER, "Payout " + money(job.payout) + ". Expect wanted level " + job.heat + " when the alarm trips.", "smirk"));
      const variant = ((game.jobIndex % 2) + 2) % 2;
      for (const name of options) lines.push(line(name, PITCHES[name][variant], variant ? "smirk" : "neutral"));
      if (game.history.some((h) => h.ambushed)) lines.push(line(FIXER, "And remember the last ambush. Choose like it matters.", "angry"));
      return lines;
    },
    debrief(game, result) {
      const lines = [];
      const crew = result.crew;
      if (result.kind === "courier") return [line(FIXER, "Package delivered, " + money(result.payout) + " in your pocket. Now the real work.", "happy")];
      if (result.outcome === "success") {
        if (result.ambushed) lines.push(line(FIXER, "You made it home with " + money(result.payout) + ". But they were parked there before the alarm. Someone sold the time and the place.", "angry"));
        else lines.push(line(FIXER, "Clean work. " + money(result.payout) + " in the floor safe and nobody was waiting for you.", "happy"));
      } else if (result.outcome === "busted") {
        lines.push(line(FIXER, "My lawyer sends his regards and his invoice. The loot is gone." + (result.ambushed ? " And they knew you were coming." : ""), "angry"));
      } else {
        lines.push(line(FIXER, "You took the scenic route and the window closed. Nothing to count tonight.", "angry"));
      }
      if (crew) {
        if (result.ambushed) lines.push(line(crew, DENIALS[crew], "nervous"));
        else if (result.outcome === "success") lines.push(line(crew, "Told you. Smooth as the bay at dawn.", "happy"));
        else lines.push(line(crew, "That one's on the road, not on me.", "nervous"));
      }
      return lines;
    },
    accusePrompt: () => line(FIXER, "Before the next job: do you want to cut anyone loose, Kai? Choose carefully.", "neutral"),
    accuseResult: (name, correct) => (correct
      ? [line(name, "It was only business, Kai.", "nervous"), line(FIXER, name + " had a detective on speed dial. That wire is worth a hundred grand to the right buyer.", "smirk")]
      : [line(name, EXITS[name], "angry"), line(FIXER, "That one was loyal. Expensive mistake.", "angry")]),
    rank(total, over) {
      if (over) return "Impounded";
      if (total >= 1200000) return "Bay legend";
      if (total >= 700000) return "Made driver";
      if (total >= 300000) return "Getaway regular";
      return "Street rat";
    },
    ending(game) {
      const title = story.rank(game.cash, game.over);
      const lines = [];
      if (game.over) {
        lines.push(line(FIXER, "Three strikes. The city keeps the car and I keep my distance.", "angry"));
      } else {
        const last = game.history[game.history.length - 1];
        if (last && last.job_id === "tide" && last.outcome === "success") lines.push(line(FIXER, "The Lucky Tide is lighter and so is my heart. You drove like the fog itself.", "happy"));
        else lines.push(line(FIXER, "The big one got away. The bay will still be here tomorrow.", "neutral"));
      }
      if (!game.informantExposed) lines.push(line(FIXER, "One more thing. The informant was " + game.informant + ", my " + CREW[game.informant].role.toLowerCase() + ". You never caught it.", "smirk"));
      lines.push(line(FIXER, "Final take: " + money(game.cash) + ". Around here that makes you a " + title.toLowerCase() + ".", "smirk"));
      return [title, lines];
    },
  };

  const DRIVE_FORMAT =
    'Reply with JSON: {"thought": "one or two short sentences in Kai\'s voice", ' +
    '"moves": ["N" | "S" | "E" | "W" | "WAIT", up to 5 moves], ' +
    '"nitro": true or false, "respray": true or false}. ' +
    "Set nitro to true to make the first move cover 2 tiles (only if nitro is above 0). " +
    "Set respray to true only when you are on the Fresh Coat tile and want to pay to clear the wanted level.";
  const MAP_LEGEND =
    "Map legend: @ you, c cop, X objective, G Garage, R Fresh Coat, " +
    ". road, : pier, = bridge, ~ water, other letters are buildings and parks. " +
    "North is up. x grows to the east, y grows to the south.";

  function extractJson(text) {
    if (!text) return null;
    const start = text.indexOf("{");
    const end = text.lastIndexOf("}");
    if (start < 0 || end <= start) return null;
    try {
      const data = JSON.parse(text.slice(start, end + 1));
      return data && typeof data === "object" ? data : null;
    } catch {
      return null;
    }
  }

  function copSteps(game) {
    const dist = new Map();
    const queue = [];
    for (const cop of game.cops) {
      dist.set(key(cop.x, cop.y), 0);
      queue.push([cop.x, cop.y]);
    }
    for (let i = 0; i < queue.length; i++) {
      const cur = queue[i];
      const d = dist.get(key(cur[0], cur[1]));
      for (const nxt of near(cur)) {
        if (!dist.has(key(nxt[0], nxt[1]))) {
          dist.set(key(nxt[0], nxt[1]), d + 1);
          queue.push(nxt);
        }
      }
    }
    return dist;
  }

  function route(game, src, dst, steps) {
    const field = game.distFrom(dst);
    const path = [];
    let cur = src;
    while (!same(cur, dst)) {
      const here = at(field, cur);
      const options = near(cur).filter((n) => at(field, n) < here);
      if (!options.length) break;
      let best = options[0];
      for (const n of options) if (at(steps, n) > at(steps, best)) best = n;
      cur = best;
      path.push(cur);
    }
    return path;
  }

  function routeSafe(path, steps, speed, margin = 1) {
    for (let i = 0; i < path.length; i++) {
      const k = key(path[i][0], path[i][1]);
      if (steps.has(k) && steps.get(k) / speed <= i + 1 + margin) return false;
    }
    return true;
  }

  function toMoves(src, path, length) {
    const moves = [];
    let cur = src;
    for (const tile of path.slice(0, length)) {
      const name = Object.keys(DIRS).find((n) => DIRS[n][0] === tile[0] - cur[0] && DIRS[n][1] === tile[1] - cur[1]);
      if (!name) break;
      moves.push(name);
      cur = tile;
    }
    return moves;
  }

  function fleeRoute(game, steps, speed, target) {
    const reach = game.distFrom(game.player);
    const pull = game.distFrom(target);
    let best = null;
    for (const [k, away] of reach) {
      if (away === 0 || away > 12) continue;
      const tile = [k % W, Math.floor(k / W)];
      let score = Math.min(at(steps, tile, 20), 16) - 0.3 * away - 0.12 * at(pull, tile, 30);
      if (near(tile).length >= 3) score += 1;
      if (tile[0] >= 24 && target[0] < 24) score -= 5;
      if (best !== null && score <= best[0]) continue;
      const path = route(game, game.player, tile, steps);
      if (path.length && routeSafe(path, steps, speed)) best = [score, path];
    }
    if (best) return best[1];
    const options = near(game.player);
    if (!options.length) return [];
    let pick = options[0];
    for (const n of options) if (at(steps, n) > at(steps, pick)) pick = n;
    return [pick];
  }

  function autopilotPlan(game, length = 4) {
    if (!game.objective) return { moves: ["WAIT"], nitro: false, respray: false, thought: "Engine idling." };
    const target = [game.objective.x, game.objective.y];
    const closest = game.nearestCop();
    if (!game.cops.length) {
      const clear = toMoves(game.player, route(game, game.player, target, new Map()), length);
      return { moves: clear.length ? clear : ["WAIT"], nitro: false, respray: false, thought: "Clean line to the objective." };
    }
    const steps = copSteps(game);
    const speed = COP_SPEED[game.wanted] || 0.45;
    const canPaint = game.stage === "escape" && game.cash >= RESPRAY_COST;
    if (canPaint && same(game.player, RESPRAY) && (closest === null || closest > 2)) return { moves: ["WAIT"], nitro: false, respray: true, thought: "Quick coat of paint and we vanish." };
    let path = route(game, game.player, target, steps);
    const gap = at(steps, target) - speed * path.length;
    const need = game.stage === "escape" ? 3 : 1;
    let thought = "Threading the gap to the objective.";
    if (!(routeSafe(path, steps, speed) && gap > need)) {
      const paint = canPaint ? route(game, game.player, RESPRAY, steps) : [];
      if (paint.length && routeSafe(paint, steps, speed) && at(steps, RESPRAY) - speed * paint.length > 3) {
        path = paint;
        thought = "Too hot for the Garage. Heading for fresh paint.";
      } else {
        path = fleeRoute(game, steps, speed, target);
        thought = "Eyes on the mirror, pulling them away first.";
      }
    }
    let moves = toMoves(game.player, path, length);
    if (!moves.length) moves = ["WAIT"];
    let nitro = false;
    if (game.nitro > 0 && closest !== null && closest <= 3 && path.length >= 2 && moves[0] !== "WAIT") {
      const d = DIRS[moves[0]];
      const straight = path[1][0] - path[0][0] === d[0] && path[1][1] - path[0][1] === d[1];
      nitro = straight && !game.copAt(path[0]) && !game.copAt(path[1]);
    }
    return { moves, nitro, respray: false, thought };
  }

  function suspicion(game) {
    const marks = Object.fromEntries(Object.keys(CREW).map((n) => [n, { ambush: 0, clean: 0 }]));
    for (const item of game.history) {
      if (item.kind !== "heist" || !item.crew) continue;
      marks[item.crew][item.ambushed ? "ambush" : "clean"] += 1;
    }
    return marks;
  }

  function autopilotCrew(game, job, options) {
    const marks = suspicion(game);
    const clean = options.filter((n) => marks[n].ambush === 0);
    const pool = clean.length ? clean : options;
    const order = job.heat >= 4 ? ["Jet", "Mika", "Bruno", "Lola"] : ["Lola", "Mika", "Bruno", "Jet"];
    const choice = order.find((n) => pool.includes(n)) || pool[0];
    return { choice, say: choice + ", you're with me. Keep it tight.", thought: "Going with the hands I trust most for this one." };
  }

  function autopilotAccuse(game, options) {
    const marks = suspicion(game);
    const suspects = options.filter((n) => marks[n].ambush >= 1 && marks[n].clean === 0);
    if (suspects.length === 1 && options.length > 1) return { choice: suspects[0], say: suspects[0] + ". Keys on the table. You're done.", thought: "Only one name was near every ambush." };
    return { choice: "nobody", say: "Nobody walks tonight. I need more than a hunch.", thought: "Not enough to burn a friend." };
  }

  class Driver {
    constructor({ model, effort, autopilot, note, code }) {
      this.model = model || DEFAULT_MODEL;
      this.effort = effort || "low";
      this.autopilot = !!autopilot;
      this.note = note || "";
      this.code = code || "";
      this.calls = 0;
      this.failures = 0;
      this.streak = 0;
      this.latency = 0;
      this.tokens = 0;
      this.jobCalls = 0;
      this.lastError = "";
    }

    label() {
      return this.autopilot ? "Autopilot" : this.model;
    }

    stats() {
      return { label: this.label(), calls: this.calls, failures: this.failures, avg_ms: this.calls ? Math.round(this.latency / this.calls) : 0, tokens: this.tokens, note: this.note };
    }

    fail(message, takeover) {
      this.failures += 1;
      this.streak += 1;
      this.lastError = String(message).slice(0, 200);
      if (this.streak >= 3) {
        this.autopilot = true;
        this.note = takeover + " Last error: " + this.lastError;
      }
      return null;
    }

    async ask(prompt, maxTokens = 900) {
      if (this.autopilot) return null;
      const started = performance.now();
      let reply = null;
      let error = "";
      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: this.model, effort: this.effort, prompt, max_tokens: maxTokens, code: this.code }),
        });
        reply = await res.json().catch(() => null);
        if (!res.ok || !reply || !reply.ok) error = (reply && reply.error) || "HTTP " + res.status;
      } catch (err) {
        error = String((err && err.message) || err);
      }
      if (error) return this.fail(error, "The model endpoint failed 3 times in a row, so the autopilot took over.");
      const elapsed = Math.round(performance.now() - started);
      this.calls += 1;
      this.jobCalls += 1;
      this.latency += elapsed;
      this.tokens += reply.tokens || 0;
      const data = extractJson(reply.content);
      if (!data) return this.fail("The reply was not valid JSON.", "The model returned unusable replies 3 times in a row, so the autopilot took over.");
      this.streak = 0;
      return { data, latency_ms: elapsed, reasoning: String(reply.reasoning || "").slice(0, 600) };
    }

    async planMoves(game) {
      const result = { ...autopilotPlan(game), source: "Autopilot", latency_ms: 0, reasoning: "" };
      if (this.autopilot || this.jobCalls >= MAX_CALLS_PER_JOB) return result;
      const prompt =
        "Current state:\n" + JSON.stringify(game.observe()) + "\n\n" + game.asciiMap() + "\n" + MAP_LEGEND + "\n\n" +
        'In "moves" each option lists the path distance to the objective and to the nearest cop after that move. ' +
        "Plan the next few moves.\n" + DRIVE_FORMAT;
      const reply = await this.ask(prompt);
      if (!reply) return result;
      const data = reply.data;
      const raw = Array.isArray(data.moves) ? data.moves : [];
      const moves = raw.slice(0, MAX_PLAN).map((m) => String(m).toUpperCase().trim()).filter((m) => DIRS[m] || m === "WAIT");
      if (!moves.length && !data.respray) return result;
      return {
        moves: moves.length ? moves : ["WAIT"],
        nitro: !!data.nitro,
        respray: !!data.respray,
        thought: String(data.thought || "").slice(0, 280),
        source: this.model,
        latency_ms: reply.latency_ms,
        reasoning: reply.reasoning,
      };
    }

    historyText(game) {
      const rows = game.history.filter((h) => h.kind === "heist").map((h) => "- " + h.job + ": crew " + (h.crew || "nobody") + ", " + (h.ambushed ? "cops were waiting before the alarm" : "no cops waiting") + ", result " + h.outcome);
      return rows.join("\n") || "- no heists yet";
    }

    crewText(options) {
      return options.map((n) => "- " + n + " (" + CREW[n].role + "): " + CREW[n].perk).join("\n");
    }

    async chooseCrew(game, job, options) {
      const fallback = { ...autopilotCrew(game, job, options), source: "Autopilot", latency_ms: 0, reasoning: "" };
      if (this.autopilot) return fallback;
      const prompt =
        "Briefing. Next job: " + job.name + " at " + job.place + ". Payout $" + cash(job.payout) + ", expected wanted level " + job.heat +
        ", grab time " + job.hold + " ticks. Site at x=" + job.site[0] + ", y=" + job.site[1] + ". The Garage is at x=" + GARAGE[0] + ", y=" + GARAGE[1] + ".\n" +
        "Cash so far: $" + cash(game.cash) + ". Busts: " + game.busts + " of 3.\n\n" +
        "Crew you can bring (pick exactly one):\n" + this.crewText(options) + "\n\n" +
        "Heist history:\n" + this.historyText(game) + "\n\n" +
        'Reply with JSON: {"thought": "private reasoning, one or two sentences", "choice": "one name from the list", "say": "one short line Kai says out loud to the crew"}';
      const reply = await this.ask(prompt, 700);
      if (!reply) return fallback;
      const choice = String(reply.data.choice || "").trim().toLowerCase();
      const match = options.find((n) => n.toLowerCase() === choice);
      if (!match) return fallback;
      return { choice: match, say: String(reply.data.say || "").slice(0, 200) || fallback.say, thought: String(reply.data.thought || "").slice(0, 280), source: this.model, latency_ms: reply.latency_ms, reasoning: reply.reasoning };
    }

    async chooseAccuse(game, options) {
      const fallback = { ...autopilotAccuse(game, options), source: "Autopilot", latency_ms: 0, reasoning: "" };
      if (this.autopilot) return fallback;
      const remaining = JOBS.slice(game.jobIndex + 1).map((j) => j.name);
      const prompt =
        "Debrief. One crew member is a police informant. You may cut one person from the crew now, or nobody.\n" +
        "If you cut the informant, ambushes stop and you earn a $100,000 bonus. If you cut a loyal member, you lose their perk for good.\n\n" +
        "Crew still in:\n" + this.crewText(options) + "\n\n" +
        "Heist history:\n" + this.historyText(game) + "\n\n" +
        "Jobs left: " + (remaining.join(", ") || "none") + ".\n" +
        'Reply with JSON: {"thought": "private reasoning, one or two sentences", "choice": "one name from the list, or nobody", "say": "one short line Kai says out loud"}';
      const reply = await this.ask(prompt, 700);
      if (!reply) return fallback;
      const choice = String(reply.data.choice || "").trim().toLowerCase();
      const match = options.find((n) => n.toLowerCase() === choice);
      return { choice: match || "nobody", say: String(reply.data.say || "").slice(0, 200) || fallback.say, thought: String(reply.data.thought || "").slice(0, 280), source: this.model, latency_ms: reply.latency_ms, reasoning: reply.reasoning };
    }
  }

  const STOP = Symbol("stop");

  class Session {
    constructor(opts) {
      this.mode = "ai";
      this.game = new Game(opts.seed);
      this.driver = new Driver(opts);
      this.speed = SPEEDS.includes(Number(opts.speed)) ? Number(opts.speed) : 1;
      this.paused = false;
      this.stopped = false;
      this.skip = false;
      this.stage = "boot";
      this.scene = [];
      this.sceneIndex = 0;
      this.prompt = null;
      this.thinking = null;
      this.radio = null;
      this.decisions = [];
      this.title = null;
      this.error = "";
      this.started = Date.now();
    }

    start() {
      this.flow().catch((err) => {
        if (err === STOP) return;
        this.error = String((err && err.message) || err).slice(0, 300);
        this.stage = "error";
      });
      return this;
    }

    check() {
      if (this.stopped) throw STOP;
    }

    tickMs() {
      return BASE_TICK_MS / this.speed;
    }

    async pause(ms, skippable) {
      let left = ms;
      let last = performance.now();
      this.skip = false;
      for (;;) {
        this.check();
        if (skippable && this.skip) {
          this.skip = false;
          return;
        }
        if (left <= 0) return;
        await wait(Math.min(40, Math.max(4, left)));
        const now = performance.now();
        if (!this.paused) left -= now - last;
        last = now;
      }
    }

    async playScene(lines) {
      this.stage = "scene";
      this.scene = lines.slice();
      this.sceneIndex = 0;
      this.prompt = null;
      for (let i = 0; i < this.scene.length; i++) {
        this.sceneIndex = i;
        await this.pause(((1.4 + 0.032 * this.scene[i].text.length) / this.speed) * 1000, true);
      }
    }

    think(what) {
      this.thinking = { what, since: performance.now(), model: this.driver.label() };
    }

    doneThinking(result, what) {
      this.thinking = null;
      this.radio = {
        what,
        thought: result.thought || "",
        source: result.source || "Autopilot",
        latency_ms: result.latency_ms || 0,
        reasoning: result.reasoning || "",
        moves: result.moves || null,
        nitro: !!result.nitro,
        respray: !!result.respray,
        choice: result.choice || null,
        t: this.game.tick,
      };
    }

    async chooseCrew(job, options) {
      const variant = (((this.game.jobIndex + 1) % 2) + 2) % 2;
      this.stage = "crew";
      this.prompt = { kind: "crew", job: job.name, options: options.map((n) => ({ name: n, role: CREW[n].role, perk: CREW[n].perk, pitch: PITCHES[n][variant] })) };
      this.think("crew");
      const result = await this.driver.chooseCrew(this.game, job, options);
      this.check();
      this.doneThinking(result, "crew");
      this.decisions.push({ kind: "crew", job: job.id, choice: result.choice, source: result.source, thought: result.thought || "" });
      await this.pause(2600 / this.speed);
      return result;
    }

    async chooseAccuse(options) {
      this.stage = "accuse";
      this.prompt = {
        kind: "accuse",
        options: options.map((n) => ({ name: n, role: CREW[n].role, perk: CREW[n].perk })),
        history: this.game.history.filter((h) => h.kind === "heist").map((h) => ({ job: h.job, crew: h.crew, ambushed: h.ambushed, outcome: h.outcome })),
      };
      this.think("accuse");
      const result = await this.driver.chooseAccuse(this.game, options);
      this.check();
      this.doneThinking(result, "accuse");
      this.decisions.push({ kind: "accuse", after: this.game.jobIndex, choice: result.choice, source: result.source, thought: result.thought || "" });
      await this.pause(2600 / this.speed);
      return result;
    }

    async drive() {
      const game = this.game;
      this.driver.jobCalls = 0;
      this.stage = "drive";
      this.prompt = null;
      while (game.phase === "drive") {
        this.think("drive");
        const plan = await this.driver.planMoves(game);
        this.check();
        this.doneThinking(plan, "drive");
        const stage = game.stage;
        const wanted = game.wanted;
        if (plan.respray) {
          game.step("RESPRAY");
          await this.pause(this.tickMs());
          if (game.phase !== "drive") break;
        }
        const moves = plan.moves && plan.moves.length ? plan.moves : ["WAIT"];
        for (let i = 0; i < moves.length; i++) {
          game.step(moves[i], !!plan.nitro && i === 0);
          await this.pause(this.tickMs());
          if (game.phase !== "drive" || game.stage !== stage || game.wanted > wanted) break;
        }
      }
    }

    async flow() {
      const game = this.game;
      await this.playScene(story.intro());
      for (let index = 0; index < JOBS.length; index++) {
        if (game.over) break;
        const job = JOBS[index];
        let crew = null;
        if (job.kind === "heist") {
          const options = game.availableCrew();
          await this.playScene(story.briefing(game, job, options));
          if (options.length) {
            const pick = await this.chooseCrew(job, options);
            crew = pick.choice;
            await this.playScene([line(PLAYER, pick.say, "smirk")]);
          }
        }
        game.startJob(index, crew);
        await this.drive();
        await this.playScene(story.debrief(game, game.lastResult));
        const options = game.availableCrew();
        const more = index < JOBS.length - 1 && !game.over;
        if (job.kind === "heist" && more && options.length > 1 && !game.informantExposed) {
          await this.playScene([story.accusePrompt()]);
          const pick = await this.chooseAccuse(options);
          let lines = [line(PLAYER, pick.say, pick.choice === "nobody" ? "neutral" : "angry")];
          if (pick.choice !== "nobody") lines = lines.concat(story.accuseResult(pick.choice, game.accuse(pick.choice)));
          await this.playScene(lines);
        }
      }
      const [title, lines] = story.ending(game);
      this.title = title;
      await this.playScene(lines);
      this.stage = "ending";
      this.prompt = null;
    }

    state() {
      const game = this.game;
      return {
        mode: this.mode,
        stage: this.stage,
        paused: this.paused,
        speed: this.speed,
        tick_ms: this.tickMs(),
        game: game.snapshot(),
        scene: this.stage === "scene" && this.scene.length ? { line: this.scene[this.sceneIndex], index: this.sceneIndex, total: this.scene.length } : null,
        prompt: this.prompt,
        thinking: this.thinking ? { what: this.thinking.what, model: this.thinking.model, elapsed_ms: Math.round(performance.now() - this.thinking.since) } : null,
        radio: this.radio,
        driver: this.driver.stats(),
        history: game.history,
        jobs: JOBS.map((j) => ({ id: j.id, kind: j.kind, name: j.name, place: j.place, payout: j.payout })),
        title: this.title,
        informant: this.stage === "ending" ? game.informant : null,
        error: this.error,
      };
    }

    summary() {
      return {
        model: this.driver.label(),
        seed: this.game.seed,
        title: this.title,
        cash: this.game.cash,
        busts: this.game.busts,
        informant: this.game.informant,
        informant_exposed: this.game.informantExposed,
        history: this.game.history,
        decisions: this.decisions,
        driver: this.driver.stats(),
        seconds: Math.round((Date.now() - this.started) / 100) / 10,
        error: this.error,
      };
    }
  }

  const IDLE = new Game(0).snapshot();
  let session = null;
  let health = { status: "checking", detail: "", locked: false };
  let healthAt = 0;

  function refreshHealth() {
    healthAt = Date.now();
    fetch("/api/health")
      .then((r) => r.json())
      .then((data) => { health = { status: data.status || "error", detail: data.detail || "", locked: !!data.locked }; })
      .catch(() => { health = { status: "error", detail: "no model endpoint", locked: false }; });
  }

  function handle(path, body = {}) {
    if (Date.now() - healthAt > 30000) refreshHealth();
    const extras = { key: health, default_model: DEFAULT_MODEL, efforts: EFFORTS, speeds: SPEEDS };
    if (path === "/api/state") return Promise.resolve(session ? { ...session.state(), ...extras } : { stage: "menu", game: IDLE, ...extras });
    if (path === "/api/summary") return Promise.resolve(session ? session.summary() : {});
    if (path === "/api/new") {
      if (session) session.stopped = true;
      const seed = body.seed === null || body.seed === undefined || body.seed === "" ? null : parseInt(body.seed, 10);
      const off = !!body.autopilot || health.status === "missing" || health.status === "rejected";
      const note = off && !body.autopilot ? (health.status === "rejected" ? "Crusoe rejected the API key, so the built-in autopilot is driving." : "No API key set: the built-in autopilot is driving.") : "";
      session = new Session({ seed, model: String(body.model || DEFAULT_MODEL).slice(0, 120), effort: EFFORTS.includes(body.effort) ? body.effort : "low", autopilot: off, note, code: body.code || "", speed: body.speed }).start();
      return Promise.resolve({ ok: true, mode: "ai", driver: session.driver.stats() });
    }
    if (!session) return Promise.resolve({ ok: false, error: "No game running." });
    if (path === "/api/input") {
      if (body.type === "continue") session.skip = true;
    } else if (path === "/api/control") {
      if (body.paused !== undefined && body.paused !== null) session.paused = !!body.paused;
      if (SPEEDS.includes(Number(body.speed))) session.speed = Number(body.speed);
    } else if (path === "/api/quit") {
      session.stopped = true;
      session = null;
    }
    return Promise.resolve({ ok: true });
  }

  window.LocalGame = { handle, Game, autopilotPlan, autopilotCrew, autopilotAccuse, story, JOBS };
})();
