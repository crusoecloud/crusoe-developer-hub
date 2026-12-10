# Crusoe Managed Post-Training Cookbook

**Recipes, datasets, rewards and a GRPO driver** for Crusoe Managed Post-Training — Crusoe's
**API** for fine-tuning and reinforcement-learning experiments.

You write the training loop in Python on your own machine and the API runs the GPU work:
forward passes, backward passes, optimiser steps, generation. You keep the logic; nothing
here needs a local GPU.

| package | import | what it is |
|---|---|---|
| `crusoe-post-training` | `crusoe.post_training` | the **SDK**: `ServiceClient` / `TrainingClient` / `SamplingClient`, the objects your loop calls |
| `crusoe-post-training-cookbook` (this one) | `crusoe.post_training_cookbook` | everything you drive them **with**: recipes, corpora, rewards, evaluation, tracking, and a training loop you can run or rewrite |

Nothing here configures an engine. How the model is sharded, which modules carry LoRA, the
context budget and the node count belong to the service, and a recipe naming one is refused
before the first request.

## Installation

```bash
pip install crusoe-post-training   # the SDK
pip install -e .                   # the cookbook — this directory
```

The SDK comes from PyPI; the cookbook is the directory you are reading, installed from source.
Both install into the `crusoe` namespace, as `crusoe.post_training` and
`crusoe.post_training_cookbook`.

With `uv`, run `uv sync` here: the lock resolves the SDK from PyPI. Extras go on that second
line — `pip install -e '.[data,ray]'`:

| extra | pulls in |
|---|---|
| `data` | the corpus builder (datasets, pandas, pyarrow, huggingface_hub) |
| `logging` | wandb / mlflow / tensorboardX |
| `ray` | distributed reward scoring |
| `ifeval` | the instruction-following graders |

Ray reward workers import the cookbook **by name**, so it must be importable as exactly
`crusoe.post_training_cookbook` — an installed package or `PYTHONPATH` pointing at `src/`, never a
nested alias.

## Quick start

### Connect

Two environment variables, read by the SDK (`crusoe.post_training.ServiceClient`) and the driver
(`crusoe.post_training_cookbook.training`) alike:

| variable | notes |
|---|---|
| `CRUSOE_API_KEY` | the key comes from the [Crusoe Console](https://console.crusoecloud.com/) |
| `CRUSOE_BASE_URL` | optional: defaults to `https://api.intelligence.crusoecloud.com`; set it only to use another endpoint |

A session **declares the models it needs when it is created**, which is how the service
reserves GPUs — and it always holds exactly one trainer, so a sampling-only session is
refused. That is why a config names the model twice.

### Run a recipe

```bash
export CRUSOE_API_KEY=<your key>   # the endpoint defaults to https://api.intelligence.crusoecloud.com;
                                   # set CRUSOE_BASE_URL only to use another one

python -m crusoe.post_training_cookbook.training --list-recipes        # what this wheel ships

# build a corpus, verify it against its recorded fingerprint, then train
python -m crusoe.post_training_cookbook.datasets gsm8k --outdir /data/gsm8k
python -m crusoe.post_training_cookbook.datasets gsm8k --outdir /data/gsm8k --check

python -m crusoe.post_training_cookbook.training --config qwen3.5-9b-base_gsm8k_e01 \
    --set paths.data=/data/gsm8k/gsm8k_train.jsonl \
    --set paths.output_dir=/data/out \
    --set logging.eval_datasets.gsm8k_test=/data/gsm8k/gsm8k_test.jsonl
```

`--config` takes a shipped recipe's **name** or a path to a YAML file; a real path always
wins, so an edited copy runs without touching the wheel. `--set dotted.key=value` overrides
any key the recipe already has — a typo exits rather than being silently ignored, because an
override that quietly does nothing looks exactly like a working run.

Three things trip up a first run:

* **`service.base_model` must be the id your service advertises.** Some deployments name a
  model by the checkout path they were launched from; pass `--set service.base_model=<that>`
  if so. The SDK fetches that model's tokenizer itself, so set `HF_HOME` on an offline box.
* **`lora.rank` must be at or under the service's cap for that model.** Over it, the adapter
  trains fine and is then refused at load.
* **LoRA alpha is 32 at every rank, and the service sets it.** A recipe has no alpha key, so
  the LoRA scale is 32 / rank: changing `lora.rank` changes the effective step size, and a
  recipe's learning rate holds only at the rank it was tuned with.
* **`rollout.temperature` is 1.0 and stays there.** The trainer computes its log-probs at 1.0,
  so any other sampling temperature biases the importance ratio — silently. The loader refuses
  a different value rather than letting you find out from a bad curve.

## Tutorials

New to this? [`tutorials/`](tutorials/) has runnable notebooks that write the loop out by
hand: sampling, supervised fine-tuning, GRPO and serving a saved checkpoint. Start with
[`01_hello_crusoe_post_training.ipynb`](tutorials/01_hello_crusoe_post_training.ipynb).
[`05_grpo_gsm8k_cookbook.ipynb`](tutorials/05_grpo_gsm8k_cookbook.ipynb)
imports the corpus, prompting and reward from this package, so what it measures is comparable
to a recipe run.

## Recipes

A recipe is one model × one task × one experiment, and `--list-recipes` prints the ones this
wheel carries. Today that is **Qwen3.5-4B**, **Qwen3.5-9B-Base**, **Qwen3.6-35B-A3B** and
**Qwen3.8-27B**, across **competitive programming** (APPS/TACO, with HumanEval and
LiveCodeBench available as eval sets), **instruction following** (the IFEval/IFBench family)
and **grade-school maths** (GSM8K), plus two **multi-turn games** (guess_number and TicTacToe; see
[Multi-turn environment recipes](#multi-turn-environment-recipes-guess_number-tictactoe)).

Each recipe's header says what every value in it rests on — measured on that pairing,
inherited from a sibling, or chosen for a stated reason — along with the results it has
produced. Read it before changing anything: several values are contracts with the service
rather than preferences.

## Multi-turn environment recipes (guess_number, TicTacToe)

Two tasks here are **games**, not prompts: the model guesses and is told "too high", or plays a
move and the opponent replies. They run through the same command as every other recipe.
`training` has two mechanisms, and the recipe picks one. A recipe with a `multi_turn:` section
is handed to the upstream environment trainer, unmodified, which owns the rollout loop, the
rewards and the opponent. It runs with `crusoe.post_training.ServiceClient` in place of the trainer's own
client. Every other recipe
runs the single-turn loop. The single-turn loop refuses a multi-turn recipe, because it would
sample one turn, never step the environment and report a near-zero reward that looks like a weak
model.

```bash
uv pip install -r requirements-games.txt   # the trainer and game versions these recipes were tuned with
export CRUSOE_API_KEY=<your key>

python -m crusoe.post_training_cookbook.training --config qwen3.6-35b-a3b_guess-number_e01
python -m crusoe.post_training_cookbook.training --config qwen3.5-4b_tictactoe_e01 --mode debug_minimal
python -m crusoe.post_training_cookbook.training --config qwen3.5-4b_tictactoe_e01 --steps 20 \
    --set optimizer.lr=1e-5 --set optimizer.min_lr=1e-5 --set logging.wandb_project=<project>
```

A multi-turn recipe uses **the same schema as every other recipe**: `service`, `paths`, `lora`,
`rollout`, `grpo`, `optimizer`, `training`, `logging` and `debug` mean the same things, and
`--steps`, `--set`, `--mode debug_minimal`, `--no-wandb` behave the same way. `multi_turn.py`
translates them onto the upstream recipe's CLIConfig: `optimizer.lr` becomes `learning_rate`,
`rollout.num_rollout` becomes `max_steps`, `paths.output_dir` becomes `log_path`,
`logging.eval_interval` becomes `eval_every`, and so on. Only the task's own knobs sit under
`multi_turn:` (`recipe`, `renderer`, and `env` for the game settings). Values upstream fixes
(LoRA rank 32, temperature 1.0, importance-sampling loss, mean-only advantages, constant LR, no
gradient clipping) are declared in the same keys and checked: any other value is refused rather
than silently ignored. The held-out set is declared in `logging.eval_datasets` /
`eval_max_prompts`, the same keys a single-turn recipe uses; the environment generates it.

guess_number's target numbers are a seeded split that the upstream recipe regenerates on every
run; `python -m crusoe.post_training_cookbook.datasets guess_number --outdir <dir>` writes it out and
re-running with `--check` compares it with a recorded md5. TicTacToe is self-play and has no corpus.

What they measured (held-out reward, one run each; steps are 0-based, s0 = untrained):

| Pairing | Result | Steps to 90% of held-out gain · wall time |
|---|---|---|
| Qwen3.6-35B-A3B × guess_number | 0.769 (s0) → **1.000 at s14**, and it holds | 4 · 8.3 min |
| Qwen3.5-4B × guess_number | −0.087 (s0) → best 0.651 (s4), dips to 0.218 (s12), ends 0.600 (s26); does not solve it | 4 · 5.1 min |
| Qwen3.6-35B-A3B × TicTacToe | −0.445 (s0) → a **0.35 plateau** from s25 (best 0.453 at s50, last 0.336 at s75) | 25 · 17.3 min |
| Qwen3.5-4B × TicTacToe | −0.906 (s0) → peaks 0.211 (s10), **decays** to 0.016 (s75) | 5 · 7.2 min |

The recipe and schedule are the same for both sizes, so model size is the only difference.
The 4B decay comes from the smaller model; it is not a property of the tasks.

## Tasks, data and rewards

Three task families ship here. They share one row schema, one build CLI and one scoring entry
point; what differs is the **label** and therefore the reward.

| Family | Datasets | Reward (`reward.kind`) | What is scored |
|---|---|---|---|
| **Code** | `apps`, `taco`, `lcb_v6`, `humaneval` (eval only) | `code` | generated Python run against the problem's test cases; `score` = fraction passed |
| **Instruction following** | `if_multi` (IFEval / IFBench family) | `ifeval` | verifiable constraints — binary, `all(constraints satisfied)` |
| **Maths** | `gsm8k` | `gsm8k` | the last `\boxed{}`, compared as a number. Binary, no partial credit |

```bash
python -m crusoe.post_training_cookbook.datasets --list                     # what is registered
python -m crusoe.post_training_cookbook.datasets <name> --outdir <dir>      # build
python -m crusoe.post_training_cookbook.datasets <name> --outdir <dir> --check   # fingerprint
python -m crusoe.post_training_cookbook.datasets <name> --outdir <dir> --stats   # row counts
```

One CLI, no per-dataset entry point. **`--check` is the one to wire into a pre-flight**: it
verifies a build against the md5 and byte counts its source records, which is what turns "the
same corpus" into a claim that can fail rather than a filename convention.

Every row is one JSON object; `data.py` batches them and `scoring/` grades them:

```json
{"input":  [{"role": "user", "content": "..."}],
 "label":  "{\"final_answer\": \"72\"}",
 "source": "gsm8k"}
```

The label's **shape** is the task's contract — test cases, constraint ids, or a final answer —
and a label matching no known contract is refused at build time rather than scoring zero
forever. Changing the task means writing a reward, not setting a flag: `reward.kind` chooses
between the ones that exist.

Two things about this data are not guessable from the task names:

* **Which grader checks an instruction-following row travels in the row's own label.** The
  reward is `all(constraints satisfied)`, so a constraint id the selected grader cannot check
  does not score low — it makes the row unsatisfiable by any output, and the run looks like a
  weak model. An unknown id therefore raises rather than scoring zero.
* **GSM8K's reward separates `no_answer` from `wrong`.** A missing `\boxed{}` is usually
  truncation, not arithmetic; the two want different fixes and both score 0. GSM8K is also
  old and public — report the change, never the absolute.

## Writing your own loop

The objects are the SDK's own, so a loop written here is portable. Pick how much of it you
want to own.

**The step, in full:**

```python
from crusoe.post_training_cookbook import types                    # crusoe.post_training.types, re-exported
from crusoe.post_training_cookbook.client import ServiceClient
from crusoe.post_training_cookbook.training import resolve_config

sc      = ServiceClient(config=resolve_config("qwen3.6-35b-a3b_apps-taco_e01"))
tc      = sc.create_training_client()                       # model + rank from the recipe
sampler = sc.create_sampling_client()

prompts = [sampler.render_prompt(msgs) for msgs in batch]
futs    = sampler.sample_batch(prompts, num_samples=10,
                               sampling_params=types.SamplingParams(max_tokens=4096,
                                                                    temperature=1.0))
results = [f.result() for f in futs]

advantages = my_advantages(results)                         # your reward, your maths
datums, texts, n_tokens = tc.build_datums(prompts, results, advantages)

fb  = tc.forward_backward(datums, loss_fn="ppo",
                          loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.2,
                                          "sequence_ratio": 1.0})
opt = tc.optim_step(types.AdamParams(learning_rate=1e-6, beta1=0.9, beta2=0.98,
                                     eps=1e-8, weight_decay=0.1, grad_clip_norm=0.5))
metrics = {**fb.result().metrics, **opt.result().metrics}

path    = tc.save_weights_for_sampler(name=f"step-{step}").result().path
sampler = sc.create_sampling_client(path)                   # the samplers now serve it
```

Both calls return futures immediately and the executor keeps them ordered; `.result()` is where
you wait. Build `AdamParams` from your config rather than passing a learning rate alone — the
SDK's defaults (`beta2=0.95`, `eps=1e-12`, no weight decay, no clipping) disagree with most
recipes, and only `learning_rate` is honoured per step.

**Four levels of control**, each built from the one above:

| | |
|---|---|
| **L1** | one `forward_backward` + one `optim_step` — the step above. Nothing but the SDK |
| **L2** | two conveniences for exactly those calls: `tc.train_step(...)` and `tc.sync_and_get_sampler(step)` |
| **L3** | the recipe layer: `Schedules` for the lr, `Evaluator` for held-out pass@1, `grpo.py` for advantages, datums, length shaping and client-side KL |
| **L4** | the whole loop from a YAML — `python -m crusoe.post_training_cookbook.training --config <name>` |

Several `forward_backward` calls before one `optim_step` accumulate into that one step. One
call with all the datums is simpler, and the service micro-batches it internally.

KL-to-reference is computed client-side: the service has no KL stage, so the driver scores each
datum with the base policy and folds low-var KL into the advantages. `grpo.kl_loss_coef: 0`
turns it off, and it is not free: the driver logs what the stage cost each step.

## Checkpoints: save, list, resume, serve

Every save point is two checkpoints under one name: a **training state** to resume from
(`mill://<session>/weights/<name>`) and a **sampler** adapter to serve
(`mill://<session>/sampler_weights/<name>`).

| Recipe key | Default | What it saves |
|---|---|---|
| `training.save_interval: N` | per recipe | both halves every N optimizer updates, named `step-NNNNNN` after the updates they hold; `0` saves none. If a sampler export fails here, the run warns and goes on |
| `training.save_final` | `true` | the training state after the last update, named for it like any other |
| `training.export_final_sampler` | `true` | the sampler after the last update |

Evals follow upstream's schedule and count updates the same way. They run before each training batch
`i` that is a multiple of `logging.eval_interval`, and before the last batch, scoring the policy after `i`
updates (`0` is the base policy). The final policy is not scored. A resumed run keeps the same schedule.
The eval labelled 20 scores exactly the policy saved as `step-000020`, so set `save_interval` to a multiple of
`logging.eval_interval`. Each save point also adds a line to `<paths.output_dir>/checkpoints.jsonl`,
recording where the data stood.

Multi-turn recipes save both halves every `training.save_interval` steps and always at the end, with one
exception: upstream's guess_number trainer does not forward the interval, so guess_number recipes save
every 20 steps whatever `training.save_interval` says (the shipped ones declare 20 to match).

**List** a session's checkpoints. Each one's `checkpoint_type` is `training` or `sampler`:

```python
import crusoe.post_training

rest = crusoe.post_training.ServiceClient().create_rest_client()
for c in rest.list_checkpoints("msess_...").result().checkpoints:
    print(c.checkpoint_type, c.checkpoint_path, c.fine_tuned_model_id)
```

**Resume** from a training state, never a sampler. The trained weights and the optimizer state (Adam
moments, step count) are both restored, so Adam picks up where the run stopped. Where that cannot be, the
weights alone are, after one warning saying why: an SDK too old to restore optimizer state cannot, and a
state saved before the service kept optimizer state has none. Adam then restarts from zero:

```bash
python -m crusoe.post_training_cookbook.training --config qwen3.5-4b_apps-taco_e01 \
    --resume-from mill://msess_.../weights/step-000050
```

`--start-step` defaults to the 50 in the name, so the learning-rate schedule and the save numbering
continue where the run stopped; a checkpoint without a step in its name needs `--start-step`. With the
same `paths.output_dir`, the data picks up exactly where `checkpoints.jsonl` says it stood. The resume needs the
recipe that saved the state, or one that differs only in its data-parallel size; another is refused with an error
saying so. In your own loop, it is `tc.load_state_with_optimizer("mill://msess_.../weights/step-000050")` on a training
client, or `crusoe.post_training.ServiceClient.create_training_client_from_state_with_optimizer(path)`;
`sc.create_training_client(checkpoint=path)` and `tc.load_state(path)` restore the weights alone.

**Serve** a sampler: during the session, `tc.create_sampling_client("mill://msess_.../sampler_weights/step-000050")`.
Once the session ends, each sampler is registered as a model, its `fine_tuned_model_id` in the listing,
and can be downloaded (below).

## Serving your adapter outside Crusoe Managed Post-Training

A checkpoint is stored in Crusoe Managed Post-Training's sampler layout, which open-source LoRA servers do not load as is.
Download it, convert it to a standard PEFT adapter, then serve it from any server that loads one:

```python
from crusoe.post_training_cookbook import weights

weights.download("mill://<session>/sampler_weights/step-10", "step10-raw")
weights.convert_lora_adapter(base_model="Qwen/Qwen3.6-35B-A3B",
                             adapter_path="step10-raw", output_path="step10-peft", format="peft")
```

Or from a shell: `python -m crusoe.post_training_cookbook.weights convert Qwen/Qwen3.6-35B-A3B step10-raw step10-peft`.

- `download` reads `CRUSOE_API_KEY` (and `CRUSOE_BASE_URL`, if set). The path is a checkpoint's
  `checkpoint_path` from `list_checkpoints`.
- `convert_lora_adapter` writes the layout `format` names; `peft` is the only one so far.
  `build_lora_adapter` (upstream's name) is the same call with `format="peft"`.
- It needs no GPU or torch and reads only the base model's `config.json` and weight index, so a Hugging
  Face id or a local copy works. `output_path` must not exist yet.
- Only the base families in `weights.VERIFIED_MODEL_TYPES` convert; any other raises `UnsupportedModelError`.
- Load the converted adapter on the base model it names, with the server's maximum LoRA rank at least twice
  the trained rank (Nemotron's Mamba `in_proj` converts at 2x). MoE adapters grow on conversion.
- The adapter follows the base checkpoint's expert layout, which LoRA servers load. Hugging Face transformers 5
  with PEFT stacks experts on load and drops Nemotron-3.5's routed-expert LoRA (PEFT maps other families back).
- Adapters for bases that store experts stacked (Qwen3.6) need PEFT 0.19.1 or later; earlier PEFT expects
  them transposed and fails to load with a size mismatch.
- `crusoe.post_training_cookbook.adapter_conversion` is the conversion alone and imports only numpy:
  `write_peft_adapter` writes the PEFT files, `load_lora_factors` returns the factors in memory.

## Limits

Crusoe Managed Post-Training bounds what one training server holds. The recipes here send one `forward_backward`
and one `optim_step` per step and stay well inside these; a loop of your own can reach them.

* **One datum**: at most 20,971,520 target entries, counted on its dense `N × K` shape (`K = 20`
  over 1,048,576 positions). Past that the call fails the same way as below, naming the datum.
* **Per server**: about 192 GiB of requests in flight (training data and sample prompts), 128 GiB
  of results (unread, plus room reserved for requests still running), and 1.5 GiB for one
  `forward_backward` request body.

A call past a per-server limit is still accepted. Its `.result()` then raises
`RequestFailedError` (category `user`) saying which limit it passed, and the SDK does not retry it:

* **The step fails whole.** Every part of the call fails, nothing of the step trains, and the
  step's `optim_step` is refused. Once that `optim_step` has returned, fix the cause the error
  names and resend the step, or skip it. A step refused only because earlier calls were still
  held fits once they have returned; one too large on its own needs smaller calls.
* **Accumulated steps fail whole too.** If you accumulate several `forward_backward` calls into
  one step and a later one is refused, what the earlier calls computed is discarded with it, even
  if their results came back: the model is as it was after the previous step, and the same client
  can resend the step once its cause is fixed, or skip it.
* **Results are held until read.** An unread result counts against the results limit for up to
  an hour, so read every future you create. A new training client on the same session, as when you
  rerun after a crash, releases what the last one left unread. A result already read can be fetched
  again for only 5 minutes.

## What you set, and what the service owns

A recipe is the **client half** of a run. Its sections — `paths`, `data`, `service`,
`lora`, `rollout`, `grpo`, `optimizer`, `reward`, `training`, `logging` — are exactly what the
driver reads, and a test fails if the driver grows a knob no shipped recipe exposes.

Not settable from a recipe, because they belong to the deployment: trainer parallelism,
sampler width and LoRA target modules, memory fractions, token-packing budgets, checkpoint
paths and node topology. A recipe naming one of those is refused at load rather than accepted
and ignored.

## The "sandbox" is resource limits, not isolation

`scoring/sandbox.py` runs **model-generated code** as the calling user, in a fresh temp
directory and its own process group, under CPU-second, address-space and task-count limits,
with a wall-clock timeout that kills the whole group and an allowlisted environment (no tokens
from the driver reach the child). That bounds runaway and fork-bombing solutions. It does
**not** isolate the filesystem, the network or syscalls: same uid, host namespaces, no seccomp.

Run reward workers where running untrusted code is acceptable — a throwaway container with no
credentials mounted and no reachable internal services — and never on a box holding secrets.

**Every verdict is decided in the parent.** The child never sees the test code; it is asked for
its return value and the comparison happens outside, on plain builtins, so a crafted `__eq__`
forges nothing.

## The pieces

| | |
|---|---|
| `training.py` | the YAML-driven driver (one-step-off async GRPO) and the only entry point |
| `config.py` | YAML loading, the `debug_minimal` overlay, and the refusal of service-owned keys |
| `grpo.py` | advantages, datums, schedules, length shaping, client-side KL |
| `data.py` | streaming jsonl, batching, and prompt rendering — chat template or plain completion |
| `datasets/` | the corpus builder: one row schema, six registered sources, fingerprinted builds |
| `scoring/` | the rewards — `code`, `ifeval`, `gsm8k` — plus the sandbox and the ray fan-out |
| `evaluator.py` | held-out pass@1 / pass@n per eval split |
| `tracking.py` | wandb / mlflow / tensorboardX / console / file, all optional |
| `weights.py` | download a checkpoint and convert it to a standard PEFT adapter |
| `client_configs/crusoe/` | the shipped recipes |
| `client.py` | the config-driven ServiceClient and the wrapped train/sample clients |
| `tutorials/` | runnable notebooks |
