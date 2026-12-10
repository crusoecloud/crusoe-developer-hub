"""crusoe.post_training_cookbook — recipes, data and the GRPO driver over the crusoe.post_training SDK.

    export CRUSOE_API_KEY=<your key>      # CRUSOE_BASE_URL only for a non-default endpoint
    python -m crusoe.post_training_cookbook.training --list-recipes        # what this wheel ships
    python -m crusoe.post_training_cookbook.training --config <recipe name, or a path to a yaml>

Layout
------
    config.py         YAML loading + the debug_minimal overlay + the server-side-key refusal
    grpo.py           the recipe math: advantages, datums, schedules, length shaping, KL
    evaluator.py      held-out pass@1 / pass@n per eval split
    client.py         config-driven ServiceClient over the crusoe.post_training SDK
    checkpoints.py    save points: a training state and a named sampler, saved together
    types.py          the data model: re-exports of crusoe.post_training.types
    data.py           streaming jsonl + chat-template rendering
    datasets/         corpus construction: one row schema, five registered datasets,
                      fingerprinted builds. Kept in-package because its output
                      format IS data.py's and scoring's contract, and a split package
                      would split that contract
    scoring/          the rewards: `code` (sandbox execution) and `ifeval` (constraint
                      checking). How to grade ONE response: sandbox + reward + adapter +
                      batch (the local thread pool); how to fan that out: distributed.py (ray
                      or thread pool, with pre-scoring) + shard.py (imported BY ray WORKERS).
                      ifevalg/ is the VENDORED IFEvalG checker registry (Apache-2.0, see
                      NOTICE) — task-specific grading code, so it lives under the grader
                      that imports it and not at the package root
    tracking.py       backend-agnostic logging (wandb / mlflow / tensorboard / console)
    weights.py        a checkpoint as a standard PEFT adapter: `download` from the
                      gateway, then `convert_lora_adapter`
                      (CLI: python -m crusoe.post_training_cookbook.weights)
    adapter_conversion/  the conversion itself: numpy only, streamed tensor by tensor, reading
                      just the base's config.json and weight index
    training.py       the entry point. Single-turn recipes run its one-step-off GRPO loop; a
                      recipe with `multi_turn:` runs the upstream environment trainer. --config
                      takes a shipped recipe's NAME as well as a path, because an
                      installed wheel keeps the recipes inside site-packages where
                      there is no path a person can type
    client_configs/   the client surface, one directory per LANE:
                        crusoe/  ready-to-run recipes for the driver above — client-side
                                 only; the service's shape comes from its model spec,
                                 never from a recipe. AUTHORED

LAZY EXPORTS
------------
Ray workers import `crusoe.post_training_cookbook.scoring.shard` BY MODULE REFERENCE, and an
`__init__` that eagerly imported the driver would drag the SDK and transformers onto
every worker. Names resolve through ``__getattr__`` (PEP 562) instead.
"""
from __future__ import annotations

__version__ = "0.3.1"

_LAZY = {
    "load_config": "config", "validate_recipe": "config", "refuse_server_side": "config",
    "Schedules": "grpo", "Evaluator": "evaluator",
    "Tracking": "tracking", "resolve_backends": "tracking",
    "DistributedReward": "scoring.distributed",
    "batches": "data", "iter_rows": "data",
    "score_responses": "scoring", "compute_score": "scoring",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    return getattr(importlib.import_module(f".{mod}", __name__), name)


def __dir__():
    return sorted(list(_LAZY) + ["__version__"])
