import os
import queue
import threading
import time
from pathlib import Path

import story
from agent import DEFAULT_BASE_URL, DEFAULT_MODEL, Driver
from engine import CREW, JOBS, Game

BASE_TICK_MS = 260
SPEEDS = (0.5, 1, 2, 4)


def load_key():
    for folder in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
        env = folder / ".env"
        try:
            text = env.read_text()
        except OSError:
            continue
        for raw in text.splitlines():
            row = raw.strip()
            if row.startswith("export "):
                row = row[7:].strip()
            if "=" not in row:
                continue
            name, _, val = row.partition("=")
            if name.strip() == "CRUSOE_API_KEY" and val.strip().strip("'\""):
                return val.strip().strip("'\"")
    return os.environ.get("CRUSOE_API_KEY", "").strip()


class Stopped(Exception):
    pass


class Session:
    def __init__(self, mode="ai", model=DEFAULT_MODEL, effort="low", seed=None, autopilot=False, paced=True, speed=1):
        self.mode = mode if mode in ("ai", "human") else "ai"
        self.game = Game(seed=seed)
        key = "" if autopilot or self.mode == "human" else load_key()
        self.driver = Driver(model=model, effort=effort, api_key=key, base_url=os.environ.get("CRUSOE_BASE_URL", DEFAULT_BASE_URL), autopilot=autopilot or not key)
        if self.mode == "human":
            self.driver.note = "You are driving."
        self.paced = paced
        self.speed = speed if speed in SPEEDS else 1
        self.paused = False
        self.lock = threading.Lock()
        self.inputs = queue.Queue()
        self.stopped = False
        self.stage = "boot"
        self.scene = []
        self.scene_index = 0
        self.prompt = None
        self.thinking = None
        self.radio = None
        self.decisions = []
        self.title = None
        self.error = ""
        self.started = time.time()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.stopped = True

    def push(self, item):
        self.inputs.put(item)

    def control(self, paused=None, speed=None):
        with self.lock:
            if paused is not None:
                self.paused = bool(paused)
            if speed is not None and float(speed) in SPEEDS:
                self.speed = float(speed)

    def check(self):
        if self.stopped:
            raise Stopped()

    def sleep(self, ms):
        if not self.paced:
            self.check()
            return
        end = time.time() + ms / 1000.0
        while True:
            self.check()
            if self.paused:
                end += 0.05
            elif time.time() >= end:
                return
            time.sleep(0.05)

    def wait_input(self, kinds, timeout=None):
        end = None if timeout is None else time.time() + timeout
        while True:
            self.check()
            if end is not None and time.time() >= end and not self.paused:
                return None
            if end is not None and self.paused:
                end += 0.1
            try:
                item = self.inputs.get(timeout=0.1)
            except queue.Empty:
                continue
            if item.get("type") in kinds:
                return item

    def tick_ms(self):
        return BASE_TICK_MS / self.speed

    def run(self):
        try:
            self.driver.resolve_model()
            self.flow()
        except Stopped:
            return
        except Exception as exc:
            with self.lock:
                self.error = type(exc).__name__ + ": " + str(exc)[:300]
                self.stage = "error"

    def play_scene(self, lines):
        with self.lock:
            self.stage = "scene"
            self.scene = list(lines)
            self.scene_index = 0
            self.prompt = None
        while True:
            with self.lock:
                if self.scene_index >= len(self.scene) - 1:
                    current = self.scene[self.scene_index] if self.scene else None
                    last = True
                else:
                    current = self.scene[self.scene_index]
                    last = False
            if not self.paced:
                if last:
                    return
                with self.lock:
                    self.scene_index += 1
                continue
            if self.mode == "ai":
                wait = (1.4 + 0.032 * len(current["text"] if current else "")) / self.speed
                self.wait_input({"continue"}, timeout=wait)
            else:
                self.wait_input({"continue"})
            if last:
                return
            with self.lock:
                self.scene_index += 1

    def kai(self, text, mood="smirk"):
        return story.line(story.PLAYER, text, mood)

    def think(self, what):
        with self.lock:
            self.thinking = {"what": what, "since": time.time(), "model": self.driver.label()}

    def done_thinking(self, result, what):
        with self.lock:
            self.thinking = None
            self.radio = {
                "what": what,
                "thought": result.get("thought", ""),
                "source": result.get("source", "Autopilot"),
                "latency_ms": result.get("latency_ms", 0),
                "reasoning": result.get("reasoning", ""),
                "moves": result.get("moves"),
                "nitro": result.get("nitro", False),
                "respray": result.get("respray", False),
                "choice": result.get("choice"),
                "t": self.game.tick,
            }

    def choose_crew(self, job, options):
        pitches = {name: story.PITCHES[name][(self.game.job_index + 1) % 2] for name in options}
        with self.lock:
            self.stage = "crew"
            self.prompt = {
                "kind": "crew",
                "job": job["name"],
                "options": [{"name": n, "role": CREW[n]["role"], "perk": CREW[n]["perk"], "pitch": pitches[n]} for n in options],
            }
        if self.mode == "human":
            while True:
                item = self.wait_input({"crew"})
                if item.get("value") in options:
                    return {"choice": item["value"], "say": item["value"] + ", you're riding with me.", "thought": "", "source": "You"}
        self.think("crew")
        result = self.driver.choose_crew(self.game, job, options)
        self.done_thinking(result, "crew")
        self.decisions.append({"kind": "crew", "job": job["id"], "choice": result["choice"], "source": result.get("source"), "thought": result.get("thought", "")})
        self.sleep(2600 / self.speed)
        return result

    def choose_accuse(self, options):
        with self.lock:
            self.stage = "accuse"
            self.prompt = {
                "kind": "accuse",
                "options": [{"name": n, "role": CREW[n]["role"], "perk": CREW[n]["perk"]} for n in options],
                "history": [
                    {"job": h["job"], "crew": h["crew"], "ambushed": h["ambushed"], "outcome": h["outcome"]}
                    for h in self.game.history if h["kind"] == "heist"
                ],
            }
        if self.mode == "human":
            while True:
                item = self.wait_input({"accuse"})
                value = item.get("value")
                if value == "nobody":
                    return {"choice": "nobody", "say": "Nobody walks tonight.", "thought": "", "source": "You"}
                if value in options:
                    return {"choice": value, "say": value + ". Keys on the table.", "thought": "", "source": "You"}
        self.think("accuse")
        result = self.driver.choose_accuse(self.game, options)
        self.done_thinking(result, "accuse")
        self.decisions.append({"kind": "accuse", "after": self.game.job_index, "choice": result["choice"], "source": result.get("source"), "thought": result.get("thought", "")})
        self.sleep(2600 / self.speed)
        return result

    def drive(self):
        game = self.game
        self.driver.new_job()
        with self.lock:
            self.stage = "drive"
            self.prompt = None
        if self.mode == "human":
            while game.phase == "drive":
                item = self.wait_input({"move"})
                with self.lock:
                    action = str(item.get("value", "WAIT")).upper()
                    if action == "RESPRAY":
                        game.step("RESPRAY")
                    elif action in ("N", "S", "E", "W", "WAIT"):
                        game.step(action, bool(item.get("nitro")))
            return
        while game.phase == "drive":
            self.think("drive")
            plan = self.driver.plan_moves(game)
            self.done_thinking(plan, "drive")
            stage = game.stage
            wanted = game.wanted
            if plan.get("respray"):
                with self.lock:
                    game.step("RESPRAY")
                self.sleep(self.tick_ms())
                if game.phase != "drive":
                    break
            for index, move in enumerate(plan.get("moves") or ["WAIT"]):
                with self.lock:
                    game.step(move, bool(plan.get("nitro")) and index == 0)
                self.sleep(self.tick_ms())
                if game.phase != "drive" or game.stage != stage or game.wanted > wanted:
                    break

    def flow(self):
        game = self.game
        self.play_scene(story.intro())
        for index, job in enumerate(JOBS):
            if game.over:
                break
            crew = None
            if job["kind"] == "heist":
                options = game.available_crew()
                self.play_scene(story.briefing(game, job, options))
                if options:
                    pick = self.choose_crew(job, options)
                    crew = pick["choice"]
                    self.play_scene([self.kai(pick["say"])])
            with self.lock:
                game.start_job(index, crew)
            self.drive()
            self.play_scene(story.debrief(game, game.last_result))
            options = game.available_crew()
            more = index < len(JOBS) - 1 and not game.over
            if job["kind"] == "heist" and more and len(options) > 1 and not game.informant_exposed:
                self.play_scene([story.accuse_prompt()])
                pick = self.choose_accuse(options)
                lines = [self.kai(pick["say"], "neutral" if pick["choice"] == "nobody" else "angry")]
                if pick["choice"] != "nobody":
                    with self.lock:
                        correct = game.accuse(pick["choice"])
                    lines += story.accuse_result(pick["choice"], correct)
                self.play_scene(lines)
        title, lines = story.ending(game)
        with self.lock:
            self.title = title
        self.play_scene(lines)
        with self.lock:
            self.stage = "ending"
            self.prompt = None

    def state(self):
        with self.lock:
            game = self.game
            snap = game.snapshot()
            scene = None
            if self.stage == "scene" and self.scene:
                scene = {"line": self.scene[self.scene_index], "index": self.scene_index, "total": len(self.scene)}
            thinking = None
            if self.thinking:
                thinking = dict(self.thinking, elapsed_ms=int((time.time() - self.thinking["since"]) * 1000))
                thinking.pop("since", None)
            return {
                "mode": self.mode,
                "stage": self.stage,
                "paused": self.paused,
                "speed": self.speed,
                "tick_ms": self.tick_ms(),
                "game": snap,
                "scene": scene,
                "prompt": self.prompt,
                "thinking": thinking,
                "radio": self.radio,
                "driver": self.driver.stats(),
                "history": game.history,
                "jobs": [{"id": j["id"], "kind": j["kind"], "name": j["name"], "place": j["place"], "payout": j["payout"]} for j in JOBS],
                "title": self.title,
                "informant": game.informant if self.stage == "ending" else None,
                "error": self.error,
            }

    def summary(self):
        return {
            "model": self.driver.label(),
            "seed": self.game.seed,
            "title": self.title,
            "cash": self.game.cash,
            "busts": self.game.busts,
            "informant": self.game.informant,
            "informant_exposed": self.game.informant_exposed,
            "history": self.game.history,
            "decisions": self.decisions,
            "driver": self.driver.stats(),
            "seconds": round(time.time() - self.started, 1),
            "error": self.error,
        }
