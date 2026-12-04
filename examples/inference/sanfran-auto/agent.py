import json
import time
from collections import deque

from openai import OpenAI

from engine import COP_SPEED, CREW, DIRS, GARAGE, JOBS, NEIGH, RESPRAY, RESPRAY_COST

DEFAULT_MODEL = "zai-org/GLM-5.4"
DEFAULT_BASE_URL = "https://api.inference.crusoecloud.com/v1"
MAX_PLAN = 5
MAX_CALLS_PER_JOB = 40

SYSTEM = (
    "You are Kai, the wheel of a small heist crew in SanFran Auto, a top-down city driving game. "
    "You drive one car on a grid of roads. Each tick you move one tile north, south, east or west, or wait. "
    "Police cars chase you once a job trips the alarm. If a cop reaches your tile you are busted and lose the loot. "
    "Cops are a little slower than you, so open roads beat dead ends. The pier and the island are dead ends. "
    "Wanted level drops by one after 5 ticks with every cop more than 6 tiles away. "
    "To finish a heist you must reach the Garage with no cop within 2 tiles. "
    "The Fresh Coat shop clears your wanted level for cash if no cop is within 2 tiles. "
    "One of your four crew members is secretly a police informant. When the informant is on a job, "
    "the cops are usually waiting before the alarm. Bad luck can also cause an ambush, but rarely. "
    "Always answer with one JSON object and nothing else."
)

DRIVE_FORMAT = (
    'Reply with JSON: {"thought": "one or two short sentences in Kai\'s voice", '
    '"moves": ["N" | "S" | "E" | "W" | "WAIT", up to 5 moves], '
    '"nitro": true or false, "respray": true or false}. '
    "Set nitro to true to make the first move cover 2 tiles (only if nitro is above 0). "
    "Set respray to true only when you are on the Fresh Coat tile and want to pay to clear the wanted level."
)

MAP_LEGEND = (
    "Map legend: @ you, c cop, X objective, G Garage, R Fresh Coat, "
    ". road, : pier, = bridge, ~ water, other letters are buildings and parks. "
    "North is up. x grows to the east, y grows to the south."
)


def extract_json(text):
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except ValueError:
        return None


def reasoning_text(message):
    for key in ("reasoning", "reasoning_content"):
        value = getattr(message, key, None)
        if not value and getattr(message, "model_extra", None):
            value = message.model_extra.get(key)
        if value:
            return str(value)
    return ""


def cop_steps(game):
    dist = {}
    queue = deque()
    for cop in game.cops:
        pos = (cop["x"], cop["y"])
        dist[pos] = 0
        queue.append(pos)
    while queue:
        cur = queue.popleft()
        for nxt in NEIGH[cur]:
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
    return dist


def route(game, src, dst, steps):
    field = game.dist_from(dst)
    path = []
    cur = src
    while cur != dst:
        options = [n for n in NEIGH[cur] if field.get(n, 99) < field.get(cur, 99)]
        if not options:
            break
        cur = max(options, key=lambda n: steps.get(n, 99))
        path.append(cur)
    return path


def route_safe(path, steps, speed, margin=1.0):
    for index, tile in enumerate(path, 1):
        if tile in steps and steps[tile] / speed <= index + margin:
            return False
    return True


def to_moves(src, path, length):
    moves = []
    cur = src
    for tile in path[:length]:
        delta = (tile[0] - cur[0], tile[1] - cur[1])
        moves.append(next(name for name, d in DIRS.items() if d == delta))
        cur = tile
    return moves


def flee_route(game, steps, speed, target):
    reach = game.dist_from(game.player)
    pull = game.dist_from(target)
    best = None
    for tile, away in reach.items():
        if away == 0 or away > 12:
            continue
        score = min(steps.get(tile, 20), 16) - 0.3 * away - 0.12 * pull.get(tile, 30)
        if len(NEIGH[tile]) >= 3:
            score += 1
        if tile[0] >= 24 and target[0] < 24:
            score -= 5
        if best is not None and score <= best[0]:
            continue
        path = route(game, game.player, tile, steps)
        if path and route_safe(path, steps, speed):
            best = (score, path)
    if best:
        return best[1]
    options = NEIGH[game.player]
    if not options:
        return []
    return [max(options, key=lambda n: steps.get(n, 99))]


def autopilot_plan(game, length=4):
    if not game.objective:
        return {"moves": ["WAIT"], "nitro": False, "respray": False, "thought": "Engine idling."}
    target = (game.objective["x"], game.objective["y"])
    near = game.nearest_cop()
    if not game.cops:
        path = route(game, game.player, target, {})
        return {"moves": to_moves(game.player, path, length) or ["WAIT"], "nitro": False, "respray": False, "thought": "Clean line to the objective."}
    steps = cop_steps(game)
    speed = COP_SPEED.get(game.wanted, 0.45)
    can_paint = game.stage == "escape" and game.cash >= RESPRAY_COST
    if can_paint and game.player == RESPRAY and (near is None or near > 2):
        return {"moves": ["WAIT"], "nitro": False, "respray": True, "thought": "Quick coat of paint and we vanish."}
    path = route(game, game.player, target, steps)
    arrival_gap = steps.get(target, 99) - speed * len(path)
    need_gap = 3 if game.stage == "escape" else 1
    thought = "Threading the gap to the objective."
    if not (route_safe(path, steps, speed) and arrival_gap > need_gap):
        paint = route(game, game.player, RESPRAY, steps) if can_paint else []
        if paint and route_safe(paint, steps, speed) and steps.get(RESPRAY, 99) - speed * len(paint) > 3:
            path = paint
            thought = "Too hot for the Garage. Heading for fresh paint."
        else:
            path = flee_route(game, steps, speed, target)
            thought = "Eyes on the mirror, pulling them away first."
    moves = to_moves(game.player, path, length) or ["WAIT"]
    nitro = False
    if game.nitro > 0 and near is not None and near <= 3 and len(path) >= 2 and moves[0] != "WAIT":
        first, second = path[0], path[1]
        straight = (second[0] - first[0], second[1] - first[1]) == DIRS[moves[0]]
        nitro = straight and not game.cop_at(first) and not game.cop_at(second)
    return {"moves": moves, "nitro": nitro, "respray": False, "thought": thought}


def suspicion(game):
    marks = {name: {"ambush": 0, "clean": 0} for name in CREW}
    for item in game.history:
        if item["kind"] != "heist" or not item["crew"]:
            continue
        key = "ambush" if item["ambushed"] else "clean"
        marks[item["crew"]][key] += 1
    return marks


def autopilot_crew(game, job, options):
    marks = suspicion(game)
    clean = [n for n in options if marks[n]["ambush"] == 0]
    pool = clean or options
    order = ["Jet", "Mika", "Bruno", "Lola"] if job["heat"] >= 4 else ["Lola", "Mika", "Bruno", "Jet"]
    choice = next((n for n in order if n in pool), pool[0])
    return {"choice": choice, "say": choice + ", you're with me. Keep it tight.", "thought": "Going with the hands I trust most for this one."}


def autopilot_accuse(game, options):
    marks = suspicion(game)
    suspects = [n for n in options if marks[n]["ambush"] >= 1 and marks[n]["clean"] == 0]
    if len(suspects) == 1 and len(options) > 1:
        name = suspects[0]
        return {"choice": name, "say": name + ". Keys on the table. You're done.", "thought": "Only one name was near every ambush."}
    return {"choice": "nobody", "say": "Nobody walks tonight. I need more than a hunch.", "thought": "Not enough to burn a friend."}


class Driver:
    def __init__(self, model=DEFAULT_MODEL, effort="low", api_key="", base_url=DEFAULT_BASE_URL, autopilot=False):
        self.model = model or DEFAULT_MODEL
        self.effort = effort
        self.autopilot = autopilot or not api_key
        self.note = "" if api_key else "No API key set: the built-in autopilot is driving."
        self.client = None
        if not self.autopilot:
            self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=40, max_retries=0)
        self.optional = {"response_format": {"type": "json_object"}}
        if effort and effort != "default":
            self.optional["extra_body"] = {"reasoning_effort": effort}
        self.calls = 0
        self.failures = 0
        self.streak = 0
        self.latency_ms = 0
        self.tokens = 0
        self.job_calls = 0
        self.last_error = ""

    def label(self):
        return "Autopilot" if self.autopilot else self.model

    def new_job(self):
        self.job_calls = 0

    def resolve_model(self):
        if self.autopilot:
            return
        try:
            ids = [m.id for m in self.client.models.list().data]
        except Exception as exc:
            self.last_error = str(exc)[:200]
            return
        if self.model in ids:
            return
        lowered = {i.lower(): i for i in ids}
        if self.model.lower() in lowered:
            self.model = lowered[self.model.lower()]
            return
        tail = self.model.split("/")[-1].lower()
        match = [i for i in ids if i.lower().endswith(tail)]
        if match:
            self.model = match[0]
        else:
            self.note = self.model + " is not in the live model list. Trying it anyway."

    def ask(self, prompt, max_tokens=900):
        if self.autopilot:
            return None
        base = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "temperature": 0.4,
            "max_tokens": max_tokens,
        }
        started = time.time()
        try:
            try:
                response = self.client.chat.completions.create(**base, **self.optional)
            except Exception as exc:
                if getattr(exc, "status_code", None) == 400 and self.optional:
                    self.optional = {}
                    response = self.client.chat.completions.create(**base)
                else:
                    raise
        except Exception as exc:
            self.failures += 1
            self.streak += 1
            self.last_error = str(exc)[:200]
            if self.streak >= 3:
                self.autopilot = True
                self.note = "The model endpoint failed 3 times in a row, so the autopilot took over. Last error: " + self.last_error
            return None
        elapsed = int((time.time() - started) * 1000)
        self.calls += 1
        self.job_calls += 1
        self.latency_ms += elapsed
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.tokens += getattr(usage, "total_tokens", 0) or 0
        message = response.choices[0].message
        data = extract_json(message.content or "")
        if data is None:
            self.failures += 1
            self.streak += 1
            self.last_error = "The reply was not valid JSON."
            if self.streak >= 3:
                self.autopilot = True
                self.note = "The model returned unusable replies 3 times in a row, so the autopilot took over."
            return None
        self.streak = 0
        return {"data": data, "latency_ms": elapsed, "reasoning": reasoning_text(message)[:600]}

    def stats(self):
        average = int(self.latency_ms / self.calls) if self.calls else 0
        return {"label": self.label(), "calls": self.calls, "failures": self.failures, "avg_ms": average, "tokens": self.tokens, "note": self.note}

    def plan_moves(self, game):
        fallback = autopilot_plan(game)
        result = dict(fallback, source="Autopilot", latency_ms=0, reasoning="")
        if self.autopilot or self.job_calls >= MAX_CALLS_PER_JOB:
            return result
        prompt = (
            "Current state:\n" + json.dumps(game.observe(), separators=(",", ":")) + "\n\n"
            + game.ascii_map() + "\n" + MAP_LEGEND + "\n\n"
            "In \"moves\" each option lists the path distance to the objective and to the nearest cop after that move. "
            "Plan the next few moves.\n" + DRIVE_FORMAT
        )
        reply = self.ask(prompt)
        if not reply:
            return result
        data = reply["data"]
        raw = data.get("moves") if isinstance(data.get("moves"), list) else []
        moves = [str(m).upper().strip() for m in raw][:MAX_PLAN]
        moves = [m for m in moves if m in DIRS or m == "WAIT"]
        if not moves and not data.get("respray"):
            return result
        return {
            "moves": moves or ["WAIT"],
            "nitro": bool(data.get("nitro")),
            "respray": bool(data.get("respray")),
            "thought": str(data.get("thought", ""))[:280],
            "source": self.model,
            "latency_ms": reply["latency_ms"],
            "reasoning": reply["reasoning"],
        }

    def history_text(self, game):
        lines = []
        for item in game.history:
            if item["kind"] != "heist":
                continue
            lines.append(
                "- " + item["job"] + ": crew " + str(item["crew"] or "nobody")
                + ", " + ("cops were waiting before the alarm" if item["ambushed"] else "no cops waiting")
                + ", result " + item["outcome"]
            )
        return "\n".join(lines) or "- no heists yet"

    def crew_text(self, options):
        return "\n".join("- " + n + " (" + CREW[n]["role"] + "): " + CREW[n]["perk"] for n in options)

    def choose_crew(self, game, job, options):
        fallback = dict(autopilot_crew(game, job, options), source="Autopilot", latency_ms=0, reasoning="")
        if self.autopilot:
            return fallback
        prompt = (
            "Briefing. Next job: " + job["name"] + " at " + job["place"]
            + ". Payout $" + format(job["payout"], ",") + ", expected wanted level " + str(job["heat"])
            + ", grab time " + str(job["hold"]) + " ticks. Site at x=" + str(job["site"][0]) + ", y=" + str(job["site"][1])
            + ". The Garage is at x=" + str(GARAGE[0]) + ", y=" + str(GARAGE[1]) + ".\n"
            "Cash so far: $" + format(game.cash, ",") + ". Busts: " + str(game.busts) + " of 3.\n\n"
            "Crew you can bring (pick exactly one):\n" + self.crew_text(options) + "\n\n"
            "Heist history:\n" + self.history_text(game) + "\n\n"
            'Reply with JSON: {"thought": "private reasoning, one or two sentences", '
            '"choice": "one name from the list", "say": "one short line Kai says out loud to the crew"}'
        )
        reply = self.ask(prompt, max_tokens=700)
        if not reply:
            return fallback
        data = reply["data"]
        choice = str(data.get("choice", "")).strip()
        match = next((n for n in options if n.lower() == choice.lower()), None)
        if not match:
            return fallback
        return {
            "choice": match,
            "say": str(data.get("say", ""))[:200] or fallback["say"],
            "thought": str(data.get("thought", ""))[:280],
            "source": self.model,
            "latency_ms": reply["latency_ms"],
            "reasoning": reply["reasoning"],
        }

    def choose_accuse(self, game, options):
        fallback = dict(autopilot_accuse(game, options), source="Autopilot", latency_ms=0, reasoning="")
        if self.autopilot:
            return fallback
        remaining = [j["name"] for j in JOBS[game.job_index + 1:]]
        prompt = (
            "Debrief. One crew member is a police informant. You may cut one person from the crew now, or nobody.\n"
            "If you cut the informant, ambushes stop and you earn a $100,000 bonus. "
            "If you cut a loyal member, you lose their perk for good.\n\n"
            "Crew still in:\n" + self.crew_text(options) + "\n\n"
            "Heist history:\n" + self.history_text(game) + "\n\n"
            "Jobs left: " + (", ".join(remaining) or "none") + ".\n"
            'Reply with JSON: {"thought": "private reasoning, one or two sentences", '
            '"choice": "one name from the list, or nobody", "say": "one short line Kai says out loud"}'
        )
        reply = self.ask(prompt, max_tokens=700)
        if not reply:
            return fallback
        data = reply["data"]
        choice = str(data.get("choice", "")).strip().lower()
        match = next((n for n in options if n.lower() == choice), None)
        return {
            "choice": match or "nobody",
            "say": str(data.get("say", ""))[:200] or fallback["say"],
            "thought": str(data.get("thought", ""))[:280],
            "source": self.model,
            "latency_ms": reply["latency_ms"],
            "reasoning": reply["reasoning"],
        }


__all__ = ["Driver", "DEFAULT_MODEL", "DEFAULT_BASE_URL", "RESPRAY", "RESPRAY_COST"]
