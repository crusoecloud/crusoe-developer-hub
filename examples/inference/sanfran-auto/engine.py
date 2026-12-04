import random
from collections import deque

W, H = 30, 18
ROAD_ROWS = (3, 6, 9, 12, 15)
ROAD_COLS = (1, 5, 9, 13, 17, 21, 23)
DRIVABLE = {".", ":", "="}
DIRS = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}
MAX_JOB_TICKS = 150
RESPRAY_COST = 20000
COP_SPEED = {1: 0.4, 2: 0.48, 3: 0.55, 4: 0.62, 5: 0.68}

GARAGE = (1, 15)
RESPRAY = (9, 15)
HANGOUT = (5, 12)

JOBS = [
    {"id": "courier", "kind": "courier", "name": "Courier run", "place": "Sundial Park", "pickup": (13, 9), "drop": (5, 3), "payout": 15000, "heat": 0, "hold": 0},
    {"id": "glint", "kind": "heist", "name": "Glint & Co. smash and grab", "place": "Glint & Co.", "site": (9, 6), "payout": 60000, "heat": 2, "hold": 3},
    {"id": "bayline", "kind": "heist", "name": "Bayline Savings vault", "place": "Bayline Savings", "site": (17, 3), "payout": 150000, "heat": 3, "hold": 3},
    {"id": "depot", "kind": "heist", "name": "Pier 9 depot lift", "place": "Pier 9 Depot", "site": (26, 6), "payout": 220000, "heat": 3, "hold": 3},
    {"id": "gallery", "kind": "heist", "name": "Neon Row gallery swap", "place": "Neon Row Gallery", "site": (21, 12), "payout": 320000, "heat": 4, "hold": 3},
    {"id": "tide", "kind": "heist", "name": "Lucky Tide casino score", "place": "Lucky Tide Casino", "site": (28, 10), "payout": 600000, "heat": 5, "hold": 4},
]

CREW = {
    "Mika": {"role": "Hacker", "perk": "Scrambles police dispatch: one less wanted level and cops start farther away."},
    "Bruno": {"role": "Muscle", "perk": "Cracks the site fast: the grab takes 1 tick instead of 3 or 4."},
    "Lola": {"role": "Inside woman", "perk": "Knows where the good stuff is: 30 percent more payout."},
    "Jet": {"role": "Second driver", "perk": "Tunes the car: 3 nitro boosts that move 2 tiles in one tick."},
}


def build_grid():
    grid = [["B"] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            if y <= 1 or x >= 24:
                grid[y][x] = "~"
            elif y == 2:
                grid[y][x] = "S"
            elif 14 <= x <= 22 and 4 <= y <= 8:
                grid[y][x] = "D"
            elif 18 <= x <= 22 and 10 <= y <= 14:
                grid[y][x] = "N"
            elif 14 <= x <= 22 and y >= 13:
                grid[y][x] = "K"
            elif 2 <= x <= 12 and 7 <= y <= 11:
                grid[y][x] = "H"
    for y in ROAD_ROWS:
        for x in range(1, 24):
            grid[y][x] = "."
    for x in ROAD_COLS:
        for y in range(3, 16):
            grid[y][x] = "."
    for x in range(2, 5):
        for y in (4, 5):
            grid[y][x] = "P"
    for x in range(10, 13):
        for y in (10, 11):
            grid[y][x] = "P"
    for x in range(24, 27):
        grid[6][x] = ":"
        grid[7][x] = ":"
    grid[7][23] = "."
    for x in range(24, 27):
        grid[12][x] = "="
        grid[13][x] = "="
    for x in range(27, 30):
        for y in range(9, 15):
            grid[y][x] = "N"
    for y in range(10, 14):
        grid[y][28] = "."
    grid[12][27] = "."
    grid[13][27] = "."
    for x in range(24, 28):
        grid[10][x] = "="
    return ["".join(row) for row in grid]


GRID = build_grid()
ROADS = [(x, y) for y in range(H) for x in range(W) if GRID[y][x] in DRIVABLE]
ROAD_SET = set(ROADS)
NEIGH = {
    (x, y): [(x + dx, y + dy) for dx, dy in DIRS.values() if (x + dx, y + dy) in ROAD_SET]
    for (x, y) in ROADS
}


def bfs(src):
    dist = {src: 0}
    queue = deque([src])
    while queue:
        cur = queue.popleft()
        for nxt in NEIGH[cur]:
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
    return dist


class Game:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.seed = seed
        self.tick = 0
        self.cash = 0
        self.loot = 0
        self.wanted = 0
        self.busts = 0
        self.player = GARAGE
        self.heading = "E"
        self.cops = []
        self.cop_seq = 0
        self.phase = "scene"
        self.job_index = -1
        self.job = None
        self.stage = None
        self.objective = None
        self.hold = 0
        self.on_job = None
        self.nitro = 0
        self.calm = 0
        self.job_ticks = 0
        self.ambushed = False
        self.crew = {name: "in" for name in CREW}
        self.informant = self.rng.choice(list(CREW))
        self.informant_exposed = False
        self.history = []
        self.log = []
        self.last_result = None
        self.over = False
        self.dist_cache = {}

    def dist_from(self, src):
        if src not in self.dist_cache:
            self.dist_cache[src] = bfs(src)
        return self.dist_cache[src]

    def say(self, text):
        self.log.append({"t": self.tick, "text": text})
        self.log = self.log[-40:]

    def available_crew(self):
        return [name for name, status in self.crew.items() if status == "in"]

    def start_job(self, index, crew=None):
        self.job_index = index
        self.job = JOBS[index]
        self.on_job = crew if crew in self.available_crew() else None
        self.phase = "drive"
        self.job_ticks = 0
        self.loot = 0
        self.wanted = 0
        self.cops = []
        self.calm = 0
        self.ambushed = False
        self.player = GARAGE
        self.heading = "E"
        self.nitro = 3 if self.on_job == "Jet" else 0
        self.last_result = None
        if self.job["kind"] == "courier":
            self.stage = "to_pickup"
            self.objective = {"x": self.job["pickup"][0], "y": self.job["pickup"][1], "label": "Pick up the package"}
        else:
            self.stage = "to_site"
            sx, sy = self.job["site"]
            self.objective = {"x": sx, "y": sy, "label": self.job["place"]}
        self.say("Job started: " + self.job["name"] + ".")

    def nearest_cop(self, pos=None):
        if not self.cops:
            return None
        dist = self.dist_from(pos or self.player)
        return min(dist.get((c["x"], c["y"]), 99) for c in self.cops)

    def cop_at(self, pos):
        return any((c["x"], c["y"]) == pos for c in self.cops)

    def legal_moves(self):
        moves = []
        px, py = self.player
        for name, (dx, dy) in DIRS.items():
            if (px + dx, py + dy) in ROAD_SET:
                moves.append(name)
        return moves

    def spawn_cop(self, lo, hi):
        dist = self.dist_from(self.player)
        taken = {(c["x"], c["y"]) for c in self.cops}
        spots = [p for p, d in dist.items() if lo <= d <= hi and p not in taken]
        if not spots:
            spots = [p for p, d in dist.items() if d >= lo and p not in taken]
        if not spots:
            return
        x, y = self.rng.choice(sorted(spots))
        self.cop_seq += 1
        self.cops.append({"id": self.cop_seq, "x": x, "y": y})

    def spawn_range(self):
        return (13, 18) if self.on_job == "Mika" else (9, 14)

    def sync_cops(self):
        lo, hi = self.spawn_range()
        while len(self.cops) < self.wanted:
            self.spawn_cop(lo, hi)
        while len(self.cops) > self.wanted:
            dist = self.dist_from(self.player)
            far = max(self.cops, key=lambda c: dist.get((c["x"], c["y"]), 0))
            self.cops.remove(far)

    def move_player(self, action, nitro):
        if action not in DIRS:
            return
        dx, dy = DIRS[action]
        px, py = self.player
        steps = 1
        if nitro and self.nitro > 0:
            steps = 2
            self.nitro -= 1
        for _ in range(steps):
            nxt = (px + dx, py + dy)
            if nxt not in ROAD_SET:
                break
            px, py = nxt
            self.heading = action
            if self.cop_at((px, py)):
                break
        self.player = (px, py)

    def move_cops(self):
        if not self.cops:
            return
        speed = COP_SPEED.get(self.wanted, 0.45)
        to_player = self.dist_from(self.player)
        ahead = self.player
        dx, dy = DIRS[self.heading]
        for _ in range(3):
            nxt = (ahead[0] + dx, ahead[1] + dy)
            if nxt not in ROAD_SET:
                break
            ahead = nxt
        to_ahead = self.dist_from(ahead)
        for index, cop in enumerate(self.cops):
            if self.rng.random() > speed:
                continue
            pos = (cop["x"], cop["y"])
            if pos == self.player:
                continue
            field = to_player
            if index % 2 == 1 and to_player.get(pos, 99) > 4:
                field = to_ahead
            taken = {(c["x"], c["y"]) for c in self.cops if c is not cop}
            options = [n for n in NEIGH[pos] if n not in taken]
            if not options:
                continue
            best = min(field.get(n, 99) for n in options)
            picks = sorted(n for n in options if field.get(n, 99) == best)
            cop["x"], cop["y"] = self.rng.choice(picks)

    def cool_down(self):
        if self.wanted == 0:
            return
        near = self.nearest_cop()
        if near is None or near > 6:
            self.calm += 1
        else:
            self.calm = 0
        if self.calm >= 5:
            self.calm = 0
            self.wanted -= 1
            if self.wanted == 0:
                self.cops = []
                self.say("Lost them. Wanted level cleared.")
            else:
                self.say("Shook one off. Wanted level " + str(self.wanted) + ".")

    def finish(self, outcome, payout=0):
        self.last_result = {
            "job": self.job["name"],
            "job_id": self.job["id"],
            "kind": self.job["kind"],
            "crew": self.on_job,
            "ambushed": self.ambushed,
            "outcome": outcome,
            "payout": payout,
        }
        self.history.append(self.last_result)
        self.phase = "debrief"
        self.stage = None
        self.objective = None
        self.cops = []
        self.wanted = 0
        self.loot = 0
        self.hold = 0

    def bust(self):
        self.busts += 1
        fine = self.cash // 10
        self.cash -= fine
        self.say("Busted. The loot is gone and the lawyer took $" + format(fine, ",") + ".")
        self.finish("busted")
        self.player = GARAGE
        if self.busts >= 3:
            self.over = True

    def arrive_site(self):
        self.stage = "grab"
        hold = self.job["hold"]
        self.hold = 1 if self.on_job == "Bruno" else hold
        chance = 0.08
        if self.on_job and self.on_job == self.informant and not self.informant_exposed:
            chance = 0.9
        if self.rng.random() < chance:
            self.ambushed = True
            self.wanted = 2
            self.spawn_cop(3, 4)
            self.spawn_cop(5, 8)
            self.say("Sirens already. The cops were waiting near " + self.job["place"] + ".")
        else:
            self.say("On site at " + self.job["place"] + ". Grabbing the goods.")
        self.objective = {"x": self.player[0], "y": self.player[1], "label": "Hold position: grabbing"}

    def finish_grab(self):
        payout = self.job["payout"]
        if self.on_job == "Lola":
            payout = int(payout * 1.3)
        self.loot = payout
        heat = self.job["heat"]
        if self.on_job == "Mika":
            heat = max(1, heat - 1)
        if self.ambushed:
            heat += 1
        self.wanted = max(self.wanted, min(5, heat))
        self.calm = 0
        self.stage = "escape"
        self.objective = {"x": GARAGE[0], "y": GARAGE[1], "label": "Bank the loot at the Garage"}
        self.say("Got $" + format(payout, ",") + ". Alarm tripped: wanted level " + str(self.wanted) + ".")

    def check_objective(self):
        if self.stage == "to_pickup" and self.player == tuple(self.job["pickup"]):
            self.stage = "to_drop"
            dx, dy = self.job["drop"]
            self.objective = {"x": dx, "y": dy, "label": "Drop the package"}
            self.say("Package on board.")
        elif self.stage == "to_drop" and self.player == tuple(self.job["drop"]):
            self.cash += self.job["payout"]
            self.say("Delivered. $" + format(self.job["payout"], ",") + " in hand.")
            self.finish("success", self.job["payout"])
        elif self.stage == "to_site" and self.player == tuple(self.job["site"]):
            self.arrive_site()
        elif self.stage == "escape" and self.player == GARAGE:
            near = self.nearest_cop()
            if near is None or near > 2:
                self.cash += self.loot
                payout = self.loot
                self.say("Garage door down. $" + format(payout, ",") + " banked.")
                self.finish("success", payout)
            elif not self.log or "too hot" not in self.log[-1]["text"]:
                self.say("Cops on the bumper: too hot to pull into the Garage.")

    def respray(self):
        if self.player != RESPRAY or self.wanted == 0 or self.cash < RESPRAY_COST:
            return False
        near = self.nearest_cop()
        if near is not None and near <= 2:
            self.say("Fresh Coat won't open the bay with cops this close.")
            return False
        self.cash -= RESPRAY_COST
        self.wanted = 0
        self.cops = []
        self.calm = 0
        self.say("New paint, new plates. Wanted level cleared for $" + format(RESPRAY_COST, ",") + ".")
        return True

    def step(self, action="WAIT", nitro=False):
        if self.phase != "drive":
            return
        self.tick += 1
        self.job_ticks += 1
        if self.stage == "grab":
            self.hold -= 1
            if self.hold <= 0:
                self.finish_grab()
        elif action == "RESPRAY":
            self.respray()
        else:
            self.move_player(action, nitro)
            if self.cop_at(self.player):
                self.bust()
                return
            self.check_objective()
        if self.phase != "drive":
            return
        self.move_cops()
        if self.cop_at(self.player):
            self.bust()
            return
        self.cool_down()
        self.sync_cops()
        if self.job_ticks >= MAX_JOB_TICKS:
            self.say("The window closed. Job abandoned.")
            self.finish("timeout")

    def accuse(self, name):
        if name not in self.available_crew():
            return None
        self.crew[name] = "cut"
        if name == self.informant:
            self.informant_exposed = True
            self.cash += 100000
            self.say(name + " was the informant. The fixer sold the wire back for $100,000.")
            return True
        self.say(name + " was loyal and walked out for good.")
        return False

    def ascii_map(self):
        rows = [list(r) for r in GRID]
        marks = [(GARAGE, "G"), (RESPRAY, "R")]
        for (x, y), ch in marks:
            rows[y][x] = ch
        if self.objective:
            rows[self.objective["y"]][self.objective["x"]] = "X"
        for c in self.cops:
            rows[c["y"]][c["x"]] = "c"
        px, py = self.player
        rows[py][px] = "@"
        return "\n".join("".join(r) for r in rows)

    def observe(self):
        target = (self.objective["x"], self.objective["y"]) if self.objective else self.player
        to_target = self.dist_from(target)
        options = []
        px, py = self.player
        for name in self.legal_moves():
            dx, dy = DIRS[name]
            nxt = (px + dx, py + dy)
            near = self.nearest_cop(nxt)
            options.append({
                "move": name,
                "to_objective": to_target.get(nxt, 99),
                "nearest_cop": near if near is not None else None,
                "exits": len(NEIGH[nxt]),
            })
        me = self.dist_from(self.player)
        return {
            "tick": self.tick,
            "job": self.job["name"] if self.job else None,
            "stage": self.stage,
            "position": {"x": px, "y": py, "heading": self.heading},
            "objective": dict(self.objective, distance=to_target.get(self.player, 99)) if self.objective else None,
            "wanted": self.wanted,
            "cops": [{"x": c["x"], "y": c["y"], "distance": me.get((c["x"], c["y"]), 99)} for c in self.cops],
            "cash": self.cash,
            "loot": self.loot,
            "nitro": self.nitro,
            "crew_on_job": self.on_job,
            "ticks_left": MAX_JOB_TICKS - self.job_ticks,
            "calm_ticks": self.calm,
            "respray": {"x": RESPRAY[0], "y": RESPRAY[1], "cost": RESPRAY_COST, "distance": me.get(RESPRAY, 99)},
            "garage": {"x": GARAGE[0], "y": GARAGE[1], "distance": me.get(GARAGE, 99)},
            "moves": options,
        }

    def snapshot(self):
        pois = [
            {"x": GARAGE[0], "y": GARAGE[1], "kind": "garage", "label": "The Garage"},
            {"x": RESPRAY[0], "y": RESPRAY[1], "kind": "respray", "label": "Fresh Coat"},
            {"x": HANGOUT[0], "y": HANGOUT[1], "kind": "hangout", "label": "Fog Noodle"},
        ]
        for index, job in enumerate(JOBS):
            if job["kind"] == "heist":
                done = any(h["job_id"] == job["id"] for h in self.history)
                pois.append({"x": job["site"][0], "y": job["site"][1], "kind": "site", "label": job["place"], "done": done, "active": index == self.job_index})
        return {
            "t": self.tick,
            "w": W,
            "h": H,
            "grid": GRID,
            "pois": pois,
            "player": {"x": self.player[0], "y": self.player[1], "h": self.heading},
            "cops": [dict(c) for c in self.cops],
            "wanted": self.wanted,
            "cash": self.cash,
            "loot": self.loot,
            "busts": self.busts,
            "nitro": self.nitro,
            "phase": self.phase,
            "stage": self.stage,
            "hold": self.hold,
            "ambushed": self.ambushed,
            "ticks_left": MAX_JOB_TICKS - self.job_ticks,
            "ticks_total": MAX_JOB_TICKS,
            "job": {"index": self.job_index, "total": len(JOBS), "name": self.job["name"] if self.job else ""},
            "objective": self.objective,
            "crew": [
                {"name": name, "role": CREW[name]["role"], "status": status, "on_job": name == self.on_job and self.phase == "drive"}
                for name, status in self.crew.items()
            ],
            "tod": max(0, self.job_index),
            "log": self.log[-6:],
            "over": self.over,
        }
