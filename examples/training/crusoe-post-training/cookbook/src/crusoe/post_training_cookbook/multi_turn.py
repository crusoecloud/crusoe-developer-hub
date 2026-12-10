"""The multi-turn mechanism: run an environment recipe through the upstream trainer.

    python -m crusoe.post_training_cookbook.training --config qwen3.6-35b-a3b_guess-number_e01

`training` routes any recipe with a `multi_turn:` section here. guess_number and TicTacToe are
environment tasks: the model acts, the environment answers, repeat until the episode ends. That
loop, with its rewards and opponent, is the upstream environment trainer
(`rl.train`), which is what these recipes were tuned with, so it runs unmodified. This module
does three things and no training:

1. THE RECIPE SPEAKS THE COOKBOOK'S SCHEMA. `service`, `lora`, `rollout`, `optimizer`, `grpo`,
   `training`, `logging`, `paths` and `debug` mean what they mean in a single-turn recipe, and
   are translated onto the upstream recipe's `CLIConfig` fields (`FIELD_MAP`). Only the knobs
   that belong to the task itself sit under `multi_turn:`.
2. WHAT UPSTREAM FIXES IS STATED, AND CHECKED. Upstream has no rank, temperature, loss,
   advantage-normalisation, LR-schedule or clipping knob on these recipes. A recipe still
   declares them in the shared vocabulary, and a value upstream cannot honour is refused
   rather than ignored (`FIXED`).
3. THE CLIENT IS OURS. Upstream constructs its own SDK's `ServiceClient`;
   `crusoe.post_training.ServiceClient` with a ServiceConfig is swapped in before the recipe is
   imported.

The game a recipe names maps to an upstream module in `_upstream.py`, the only place either
upstream package is named.
"""
from __future__ import annotations

import runpy
import sys

from . import renderers
from ._upstream import GAMES, missing_game_requirements, sdk_module
from .config import SERVICE_SECTION

#: Cookbook key -> upstream CLIConfig field. The same names as the single-turn schema.
FIELD_MAP = {
    (SERVICE_SECTION, "base_model"): "model_name",
    ("paths", "model_name"): "wandb_name",            # the run's name
    ("paths", "output_dir"): "log_path",
    ("rollout", "batch_size"): "batch_size",
    ("rollout", "n_samples_per_prompt"): "group_size",
    ("rollout", "max_response_len"): "max_tokens",
    ("rollout", "num_rollout"): "max_steps",
    ("optimizer", "lr"): "learning_rate",
    ("training", "save_interval"): "save_every",
    ("logging", "eval_interval"): "eval_every",
    ("logging", "wandb_project"): "wandb_project",
}

#: Cookbook keys whose value upstream fixes. Declared in the recipe so the algorithm is written
#: down in the same vocabulary as every other recipe; any other value is refused, because
#: upstream would silently run its own.
FIXED = {
    ("lora", "rank"): 32,                              # rl.train.Config.lora_rank default
    ("rollout", "temperature"): 1.0,                   # rl.train.Config.temperature default
    ("grpo", "loss_fn"): "importance_sampling",        # rl.train.Config.loss_fn default
    ("grpo", "normalize_advantages"): False,           # advantage = reward - group mean, no std
    ("optimizer", "lr_decay_iters"): 0,                # constant LR: no schedule upstream
    ("optimizer", "clip_grad"): 0.0,                   # AdamParams.grad_clip_norm never passed
}
#: What each supported upstream recipe does with the held-out set. The shared keys say WHAT is
#: evaluated, exactly as in a single-turn recipe: `logging.eval_datasets` names the split
#: (its source is "upstream": the environment generates it) and `logging.eval_max_prompts` its
#: size. Where the size is a CLIConfig field it is mapped; where upstream fixes it, it is checked.
HELDOUT = {
    "guess_number": {"split": "guess_number_heldout", "size_fixed": 103},   # 1024 - int(1024 * 0.9)
    "tictactoe": {"split": "tictactoe_heldout", "size_field": "num_test_datapoints"},
}

#: Keys whose value must equal another key's (constant LR means min_lr == lr).
EQUAL = {("optimizer", "min_lr"): ("optimizer", "lr")}

#: Every section a multi-turn recipe may carry.
SECTIONS = frozenset({SERVICE_SECTION, "paths", "lora", "rollout", "optimizer", "grpo",
                      "training", "logging", "debug", "multi_turn"})
#: Keys inside those sections that are not mapped or fixed but are still legitimate.
EXTRA_KEYS = {SERVICE_SECTION: {"backend"}, "multi_turn": {"recipe", "renderer", "env"},
              "logging": {"eval_datasets", "eval_max_prompts"},
              "debug": {"rollout_batch_size", "n_samples_per_prompt", "max_response_len",
                        "num_rollout"}}

#: Command-line flags that only mean something to the single-turn loop.
SINGLE_TURN_ONLY_FLAGS = ("resume_from", "start_step")


def is_multi_turn(cfg: dict) -> bool:
    return isinstance(cfg.get("multi_turn"), dict)


def _get(cfg, path):
    node = cfg
    for part in path:
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def validate(cfg: dict) -> dict:
    """Every problem with a multi-turn recipe, reported together."""
    known = {k for k in FIELD_MAP} | set(FIXED) | set(EQUAL)
    problems = [f"unknown section {s!r}" for s in cfg if s not in SECTIONS]
    for section in SECTIONS & set(cfg):
        body = cfg[section] if isinstance(cfg[section], dict) else {}
        for key in body:
            if (section, key) not in known and key not in EXTRA_KEYS.get(section, ()):
                problems.append(f"{section}.{key} has no meaning on the multi-turn path")
    mt = cfg["multi_turn"]
    if mt.get("recipe") not in GAMES:
        problems.append(f"multi_turn.recipe must name a game: one of {', '.join(sorted(GAMES))}")
    if not isinstance(mt.get("env", {}), dict):
        problems.append("multi_turn.env must be a mapping of the task's own CLIConfig fields")
    owned = set(FIELD_MAP.values()) | {"renderer_name"} | {
        h["size_field"] for h in HELDOUT.values() if "size_field" in h}
    clash = set(mt.get("env") or {}) & owned
    if clash:
        problems.append(f"multi_turn.env sets {sorted(clash)}, which the shared sections own")
    held = HELDOUT.get(mt.get("recipe"))
    if held is None:
        problems.append(f"multi_turn.recipe {mt.get('recipe')!r} is not a supported upstream "
                        f"recipe ({sorted(HELDOUT)})")
    else:
        if _get(cfg, ("logging", "eval_datasets")) != {held["split"]: "upstream"}:
            problems.append(f"logging.eval_datasets must be {{{held['split']}: upstream}}: the "
                            "held-out set is generated by the environment")
        size = _get(cfg, ("logging", "eval_max_prompts"))
        if "size_fixed" in held and size != held["size_fixed"]:
            problems.append(f"logging.eval_max_prompts={size!r}: upstream fixes the held-out "
                            f"set at {held['size_fixed']}")
        if "size_field" in held and not isinstance(size, int):
            problems.append("logging.eval_max_prompts must be an int (the held-out set size)")
    if not _get(cfg, (SERVICE_SECTION, "base_model")):
        problems.append(f"{SERVICE_SECTION}.base_model is required")
    for path, want in FIXED.items():
        have = _get(cfg, path)
        if have is None:
            problems.append(f"{'.'.join(path)} must be declared ({want!r}: upstream fixes it)")
        elif have != want:
            problems.append(f"{'.'.join(path)}={have!r} cannot be honoured: upstream runs {want!r}")
    for path, other in EQUAL.items():
        if _get(cfg, path) != _get(cfg, other):
            problems.append(f"{'.'.join(path)} must equal {'.'.join(other)} (constant LR upstream)")
    if problems:
        raise ValueError("multi-turn recipe: " + "; ".join(problems))
    return cfg


def cli_args(cfg: dict) -> list[str]:
    """The upstream recipe's chz argv, built from the shared sections plus `multi_turn`."""
    out = {}
    for path, field in FIELD_MAP.items():
        value = _get(cfg, path)
        if value is not None:
            out[field] = value
    field = HELDOUT[cfg["multi_turn"]["recipe"]].get("size_field")
    if field:
        out[field] = cfg["logging"]["eval_max_prompts"]
    if cfg["multi_turn"].get("renderer"):
        out["renderer_name"] = cfg["multi_turn"]["renderer"]
    out.update(cfg["multi_turn"].get("env") or {})
    # Upstream's default is "ask": an existing log dir becomes an interactive prompt, which
    # under nohup or CI is an EOFError minutes in. Fail at once instead.
    out["behavior_if_log_dir_exists"] = "raise"
    return [f"{k}={'true' if v is True else 'false' if v is False else v}" for k, v in out.items()]


def install_service_client(base_model: str) -> None:
    """Make upstream's `ServiceClient(...)` return ONE `crusoe.post_training.ServiceClient`,
    whose session declares `base_model`.

    One session per run, not per call. Upstream constructs a client in `rl.train.main` and a
    SECOND one for TicTacToe's `test_opponent: base_model` (tictactoe.py, to sample the
    untrained base). A fresh SDK client per call would provision a second session, trainer and
    sampler, just to play the opponent. The first call builds the session; every later call gets
    the same client, and the opponent's `create_sampling_client(base_model=...)` is served from
    it. The recipe passes `base_url=None`; the Crusoe Managed Post-Training client resolves CRUSOE_BASE_URL /
    CRUSOE_API_KEY as it does for every recipe.
    """
    import crusoe.post_training as sdk

    session = {}

    def factory(*args, **kw):
        if "client" not in session:
            if kw.get("service_config") is None:
                rank = FIXED[("lora", "rank")]
                kw["service_config"] = sdk.ServiceConfig(
                    training_client_base_models=[sdk.TrainingBaseModelConfig(
                        base_model=base_model, config=sdk.LoraTraining(rank=rank))],
                    sampling_client_base_models=[sdk.SamplingBaseModelConfig(
                        base_model=base_model, config=sdk.LoraSampling(max_rank=rank))])
            session["client"] = sdk.ServiceClient(*args, **kw)
        return session["client"]

    sdk_module().ServiceClient = factory


def run(cfg: dict) -> None:
    """Run a validated multi-turn recipe through the upstream environment trainer."""
    missing = missing_game_requirements()
    if missing:
        # Checked before the session opens, so a missing install costs nothing on the service.
        raise SystemExit(f"the game recipes need {', '.join(missing)}, which this package does not "
                         "install: uv pip install -r requirements-games.txt")
    # Upstream resolves renderer_name from its own registry, which holds ours only once registered.
    if renderers.is_ours(cfg["multi_turn"].get("renderer")):
        renderers.register()
    install_service_client(cfg[SERVICE_SECTION]["base_model"])
    module = GAMES[cfg["multi_turn"]["recipe"]]
    sys.argv = [module] + cli_args(cfg)
    print(f"[crusoe] multi-turn recipe: {module} (upstream environment trainer)", flush=True)
    runpy.run_module(module, run_name="__main__", alter_sys=True)
