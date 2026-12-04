import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent import DEFAULT_MODEL
from engine import Game
from session import SPEEDS, Session, load_key

WEB = Path(__file__).resolve().parent / "web"
IDLE = Game(seed=0).snapshot()
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}
EFFORTS = ("default", "none", "low", "medium", "high", "max")

current = {"session": None}
guard = threading.Lock()
key_check = {"key": None, "status": "missing", "detail": ""}


def check_key():
    now = time.time()
    if now - key_check.get("read", 0) < 2:
        return
    key_check["read"] = now
    key = load_key()
    with guard:
        if key == key_check["key"] and key_check["status"] != "checking":
            return
        if not key:
            key_check.update(key=key, status="missing", detail="")
            return
        key_check.update(key=key, status="checking", detail="")

    def probe():
        from openai import OpenAI
        try:
            client = OpenAI(base_url=os.environ.get("CRUSOE_BASE_URL", "https://api.inference.crusoecloud.com/v1"), api_key=key, timeout=15, max_retries=0)
            ids = [m.id for m in client.models.list().data]
            status, detail = "ok", ", ".join(i for i in ids if "glm" in i.lower())
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            status = "rejected" if code in (401, 403) else "error"
            detail = (str(code) + " " if code else "") + type(exc).__name__
        with guard:
            if key_check["key"] == key:
                key_check.update(status=status, detail=detail)

    threading.Thread(target=probe, daemon=True).start()


def key_info():
    check_key()
    with guard:
        return {"status": key_check["status"], "detail": key_check["detail"]}


def new_session(body):
    mode = body.get("mode", "ai")
    effort = body.get("effort", "low")
    if effort not in EFFORTS:
        effort = "low"
    seed = body.get("seed")
    try:
        seed = int(seed) if seed not in (None, "") else None
    except (TypeError, ValueError):
        seed = None
    speed = body.get("speed", 1)
    try:
        speed = float(speed)
    except (TypeError, ValueError):
        speed = 1
    session = Session(
        mode=mode,
        model=str(body.get("model") or DEFAULT_MODEL)[:120],
        effort=effort,
        seed=seed,
        autopilot=bool(body.get("autopilot")) or key_info()["status"] == "rejected",
        speed=speed if speed in SPEEDS else 1,
    )
    if mode != "human" and key_info()["status"] == "rejected":
        session.driver.note = "Crusoe rejected the API key, so the built-in autopilot is driving."
    with guard:
        old = current["session"]
        if old:
            old.stop()
        current["session"] = session.start()
    return session


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if os.environ.get("SANFRAN_LOG"):
            super().log_message(fmt, *args)

    def send_json(self, data, status=200):
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 10000:
            return {}
        try:
            data = json.loads(self.rfile.read(length))
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/state":
            session = current["session"]
            if not session:
                self.send_json({"stage": "menu", "game": IDLE, "key": key_info(), "default_model": DEFAULT_MODEL, "efforts": EFFORTS, "speeds": SPEEDS})
                return
            data = session.state()
            data["key"] = key_info()
            data["default_model"] = DEFAULT_MODEL
            data["efforts"] = EFFORTS
            data["speeds"] = SPEEDS
            self.send_json(data)
            return
        if path == "/api/summary":
            session = current["session"]
            self.send_json(session.summary() if session else {})
            return
        if path == "/backend.js":
            raw = b"window.SERVER_BACKEND = true;\n"
            self.send_response(200)
            self.send_header("Content-Type", TYPES[".js"])
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (WEB / name).resolve()
        if WEB not in target.parents or not target.is_file():
            self.send_error(404)
            return
        raw = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", TYPES.get(target.suffix, "application/octet-stream"))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        path = self.path.split("?")[0]
        body = self.read_body()
        if path == "/api/new":
            session = new_session(body)
            self.send_json({"ok": True, "mode": session.mode, "driver": session.driver.stats()})
            return
        session = current["session"]
        if not session:
            self.send_json({"ok": False, "error": "No game running."}, 409)
            return
        if path == "/api/input":
            session.push({"type": str(body.get("type", "")), "value": body.get("value"), "nitro": bool(body.get("nitro"))})
            self.send_json({"ok": True})
            return
        if path == "/api/control":
            session.control(paused=body.get("paused"), speed=body.get("speed"))
            self.send_json({"ok": True})
            return
        if path == "/api/quit":
            with guard:
                session.stop()
                current["session"] = None
            self.send_json({"ok": True})
            return
        self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description="SanFran Auto: watch GLM-5.4 drive a heist crew, or drive it yourself.")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    status = "Crusoe key found" if load_key() else "no CRUSOE_API_KEY found, the autopilot will drive"
    print("SanFran Auto on http://" + args.host + ":" + str(args.port) + " (" + status + ")", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
