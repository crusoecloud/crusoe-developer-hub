import argparse
import json
import time
from pathlib import Path

from agent import DEFAULT_MODEL
from session import Session, load_key


def main():
    parser = argparse.ArgumentParser(description="Play SanFran Auto without the browser and save the results.")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--autopilot", action="store_true")
    parser.add_argument("--out", default="runs/live_run.json")
    args = parser.parse_args()
    if not args.autopilot and not load_key():
        print("No CRUSOE_API_KEY in the environment or .env, so the autopilot will drive.")
    results = []
    for number in range(args.games):
        seed = args.seed + number if args.seed is not None else int(time.time()) + number
        session = Session(mode="ai", model=args.model, effort=args.effort, seed=seed, autopilot=args.autopilot, paced=False)
        session.run()
        result = session.summary()
        results.append(result)
        outcomes = ", ".join(h["job_id"] + "=" + h["outcome"] + ("(ambush)" if h["ambushed"] else "") for h in result["history"])
        stats = result["driver"]
        print("Game " + str(number + 1) + " seed " + str(seed) + ": " + str(result["title"]) + ", $" + format(result["cash"], ",")
              + ", informant " + result["informant"] + (" caught" if result["informant_exposed"] else " not caught"))
        print("  " + outcomes)
        print("  driver " + stats["label"] + ": " + str(stats["calls"]) + " calls, " + str(stats["failures"]) + " failures, "
              + str(stats["avg_ms"]) + " ms average, " + str(stats["tokens"]) + " tokens" + (" | " + stats["note"] if stats["note"] else ""))
        if result["error"]:
            print("  error: " + result["error"])
    out = Path(__file__).resolve().parent / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "effort": args.effort, "games": results}, indent=2))
    print("Saved " + str(out))


if __name__ == "__main__":
    main()
