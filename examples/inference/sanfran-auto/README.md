# SanFran Auto

An anime-styled getaway game where an LLM does the driving, powered by GLM-5.4 on Crusoe Managed Inference. The model plays Kai, the wheel of a small heist crew in a foggy bay city. Each job it plans the route tile by tile, picks one crew member to bring, and works out which of the four is talking to the police.

![GLM-5.4 driving back to the Garage after the first heist, with its plan drawn on the road and its thought in the speech bubble](docs/hero.gif)

**[Play it live](https://sanfran-auto.vercel.app)** No sign-in. Press Start the night and watch.

You watch, the model plays. Its plan is drawn on the road, its thoughts show as a speech bubble, and its crew picks play out on a character-select screen. Every decision is one chat completion against `zai-org/GLM-5.4`, with the game state sent as JSON plus an ASCII map and the reply parsed as JSON.

## What it shows

- **Structured output under pressure**: each driving call returns up to five moves, a nitro flag and a respray flag as one JSON object.
- **Reasoning over history**: when the informant rides along, the police are usually waiting before the alarm. The model reads the record of past jobs and decides who to trust and who to cut.
- **Latency you can see**: the HUD shows the call count and the average time per call while the car moves.
- **A fallback that keeps the demo alive**: an unusable reply is replaced by one move from a built-in route planner, and three failures in a row hand it the wheel for the rest of the night.

## Run it

Requirements: Python 3.10 or newer and a Crusoe API key.

```bash
pip install -r requirements.txt
```

```bash
cp env.example .env
```

Put your key in `.env`, then start the game and open http://127.0.0.1:8765:

```bash
python3 server.py
```

The title screen says whether Crusoe accepted the key. Without a working key the built-in autopilot drives, so the game still runs offline.

## Settings

- **Driver model**: any chat model id served by Crusoe. The default is `zai-org/GLM-5.4`.
- **Thinking**: the `reasoning_effort` value sent with each call.
- **Seed**: fixes the informant and the police spawns, so two models can be compared on the same night.

Space or a click skips a line of dialogue. `P` pauses. The speed button cycles 0.5x, 1x, 2x and 4x.

## Run without the browser

`headless.py` plays whole games as fast as the model answers and saves every decision to `runs/`:

```bash
python3 headless.py --games 3 --seed 1
```

Add `--autopilot` to play without calling the model.

## Record a clip

`tools/record.mjs` opens the game in headless Chrome, starts a night and saves a video. It needs Node 22 or newer, Chrome and ffmpeg, with the game server running:

```bash
node tools/record.mjs --jobs=2 --speed=2 --out=recordings/sanfran-auto-demo.mp4
```

`--jobs` is how many jobs to capture before stopping, `--seconds` caps the length, `--seed` fixes the night.

## Deploy to Vercel

The same front end runs without the Python server. `web/game.js` plays the whole game in the browser, and `api/chat.js` is a small server function that forwards each model call to Crusoe, so the API key never reaches the page.

```bash
npx vercel link
```

```bash
npx vercel env add CRUSOE_API_KEY production
```

```bash
npx vercel deploy --prod
```

Optional environment variables for the deployment:

- `ALLOWED_MODELS`: comma-separated model ids visitors may pick. Defaults to `zai-org/GLM-5.4`. `*` allows any.
- `ACCESS_CODE`: when set, the title screen asks for this code before the model will drive.
- `RATE_LIMIT_PER_MINUTE`: calls allowed per visitor address per minute. Defaults to 90.

Anyone who can open the deployed page spends tokens on your key, so set `ACCESS_CODE` or turn on Vercel's deployment protection for anything you do not want public.

To try the Vercel build on your own machine:

```bash
node tools/dev.mjs
```

## How it works

| File | What it holds |
| --- | --- |
| `engine.py` | The city grid, police chases, heat, the respray shop, six jobs and the informant |
| `agent.py` | The prompts sent to the model, reply parsing, and the autopilot it falls back to |
| `story.py` | Briefings, crew pitches, debriefs and endings |
| `session.py` | The game loop: scenes, crew pick, driving, accusations |
| `server.py` | A small local web server and JSON API |
| `headless.py` | Plays games without the browser and saves the decisions |
| `web/` | The canvas renderer and HUD, plus `game.js`, the in-browser port of the four game files above |
| `api/` | Server functions for the Vercel build: `chat.js` calls Crusoe, `health.js` checks the key |
| `tools/` | `record.mjs` records a clip, `dev.mjs` serves the Vercel build locally |

## The rules

- Reach the job site, hold still while the crew grabs the goods, then get back to the Garage with no police within two tiles.
- Heat drops by one after five ticks with every police car more than six tiles away. Fresh Coat clears it for $20,000.
- Getting caught three times ends the night.
- When the informant rides along, the police are usually waiting before the alarm. Cutting the informant pays $100,000. Cutting a loyal crew member loses their perk for good.

## Cost

A full night is about 60 to 70 calls and roughly 60,000 tokens on GLM-5.4. Model calls are billed to the key in use.

## License

MIT. See [LICENSE](LICENSE).

[All inference examples](../README.md)
