"""Config loading — the YAML is the single source of truth for a run.

The recipe is CLIENT-side only: which service, which base model, how to sample, how to
compute advantages, how to score. Everything about the engines (parallelism, framework,
LoRA targets, context budgets) lives in the service's model spec and is refused here if
a recipe tries to carry it. `debug_minimal` overlays the config's own `debug:`
block onto rollout/training for a tiny smoke test.
"""
from __future__ import annotations

import warnings

import yaml

#: Recipe sections that configure the SERVICE, not the client. The service reads its model
#: spec instead, so a recipe carrying one would be accepted-and-ignored — the silent-drop
#: class this package refuses everywhere else.
SERVER_SIDE_SECTIONS = ("framework", "training_backend", "generation_backend", "compute")
#: `lora` keys the service decides from its spec row (targets are pinned attention-only).
SERVER_SIDE_LORA_KEYS = ("target_modules", "enabled", "alpha", "dropout")

REQUIRED_SECTIONS = ("paths", "rollout", "grpo", "optimizer", "reward", "training")

#: The recipe section addressing the service.
SERVICE_SECTION = "service"
#: The section's name before the cookbook was renamed; still read, with a warning.
LEGACY_SERVICE_SECTION = "mill"


def service_section(cfg: dict) -> dict:
    """A recipe's service section, empty when it has none."""
    return cfg.get(SERVICE_SECTION) or {}


def _warn_legacy_service_section() -> None:
    warnings.warn(f"the recipe section `{LEGACY_SERVICE_SECTION}` is deprecated and will be removed in a "
                  f"future release; rename it `{SERVICE_SECTION}`.", FutureWarning, stacklevel=3)


def adopt_legacy_service_section(cfg: dict) -> None:
    """Rename a recipe's legacy `mill` section to `service` in place; refuse a recipe carrying both."""
    if LEGACY_SERVICE_SECTION not in cfg:
        return
    if SERVICE_SECTION in cfg:
        raise ValueError(f"recipe carries both `{SERVICE_SECTION}` and its old name "
                         f"`{LEGACY_SERVICE_SECTION}`; keep only `{SERVICE_SECTION}`")
    _warn_legacy_service_section()
    cfg[SERVICE_SECTION] = cfg.pop(LEGACY_SERVICE_SECTION)


def service_override_path(parts: list[str]) -> list[str]:
    """A `--set` key's dotted parts, a legacy `mill.` prefix read as `service.`."""
    if not parts or parts[0] != LEGACY_SERVICE_SECTION:
        return parts
    _warn_legacy_service_section()
    return [SERVICE_SECTION, *parts[1:]]


def load_config(path: str, mode: str = "normal") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    adopt_legacy_service_section(cfg)
    if mode == "debug_minimal":
        cfg = _apply_debug(cfg)
    return cfg


def refuse_server_side(cfg: dict) -> dict:
    """Refuse a config that carries engine configuration; return it unchanged otherwise.

    Wired into ServiceClient construction so it runs before the first request, not minutes
    into a run. Does NOT require the full recipe shape: a dict with only `service` is the
    documented client minimum.
    """
    stray = [k for k in SERVER_SIDE_SECTIONS if cfg.get(k) not in (None, {}, "")]
    if stray:
        raise ValueError(
            f"recipe carries server-side sections {stray}: engines are configured by the "
            "service's model spec, and a recipe key nothing reads would be silently ignored. "
            "Remove them; keep service/lora.rank/rollout/grpo/optimizer/reward.")
    lora = cfg.get("lora") or {}
    stray_lora = [k for k in SERVER_SIDE_LORA_KEYS if k in lora]
    if stray_lora:
        raise ValueError(
            f"lora.{stray_lora} is not a recipe knob: LoRA targets are set by the driver and "
            "alpha by the service (32 at every rank). Only lora.rank is read.")
    return cfg


def validate_recipe(cfg: dict) -> dict:
    """The driver's check: refuse_server_side plus every section training.py reads, reported
    together rather than as a KeyError from whichever reader gets there first. A recipe with a
    `multi_turn:` section is checked against the multi-turn mechanism's contract instead."""
    refuse_server_side(cfg)
    if isinstance(cfg.get("multi_turn"), dict):
        from .multi_turn import validate
        return validate(cfg)
    missing = [k for k in REQUIRED_SECTIONS if not isinstance(cfg.get(k), dict)]
    if missing:
        raise ValueError(f"recipe is missing sections {missing}")
    if not service_section(cfg).get("base_model"):
        raise ValueError("recipe needs service.base_model (the service's model id)")
    if not (cfg.get("lora") or {}).get("rank"):
        raise ValueError("recipe needs lora.rank")
    require_unit_temperature(cfg)
    require_synchronous_refill(cfg)
    return cfg


def pipeline_depth(cfg: dict) -> int:
    """`async_config.max_steps_off_policy`: batches in flight at once; 0 is synchronous, on-policy."""
    return max(0, int((cfg.get("async_config", {}) or {}).get("max_steps_off_policy", 1)))


def require_synchronous_refill(cfg: dict) -> None:
    """The refill samples the current policy while it prepares a batch, so it needs the synchronous loop."""
    grpo = cfg.get("grpo") or {}
    if not grpo.get("dynamic_sampling_refill"):
        return
    if grpo.get("dynamic_sampling") and pipeline_depth(cfg) == 0:
        return
    raise ValueError("grpo.dynamic_sampling_refill needs grpo.dynamic_sampling: true and "
                     "async_config.max_steps_off_policy: 0")


#: The knobs that used to schedule a rollout temperature. They cannot exist while the head pins
#: the training forward at 1.0 — refused by name so an old recipe fails loudly, not silently.
_TEMPERATURE_SCHEDULE_KEYS = ("temperature_min", "temperature_decay_steps")


def require_unit_temperature(cfg: dict) -> None:
    """Rollouts MUST sample at temperature 1.0: the head computes training log-probs at 1.0 by
    contract (its loss allowlist refuses a `temperature` key), so any other rollout temperature
    makes exp(train_lp - sample_lp) a biased importance ratio — with a 200 and no metric that
    shows it. The same accept-and-ignore class the head's refusal closed, one layer out."""
    ro = cfg.get("rollout") or {}
    temp = ro.get("temperature", 1.0)
    if float(temp) != 1.0:
        raise ValueError(
            f"rollout.temperature={temp!r} but the head trains its forward at temperature 1.0 "
            "(the loss allowlist refuses `temperature`), so the importance ratio would be biased. "
            "Set rollout.temperature: 1.0. logging.eval_temperature is unaffected (eval never trains).")
    stale = [k for k in _TEMPERATURE_SCHEDULE_KEYS if k in ro]
    if stale:
        raise ValueError(f"rollout.{stale} are not supported: rollout temperature is pinned at "
                         "1.0 while the head trains at 1.0, so there is nothing to decay.")


def _apply_debug(cfg: dict) -> dict:
    """Overlay the config's `debug:` block onto rollout/training for a tiny smoke test."""
    dbg = cfg.get("debug", {}) or {}
    ro, tr = cfg.setdefault("rollout", {}), cfg.setdefault("training", {})
    for k in ("batch_size", "n_samples_per_prompt", "max_response_len", "num_rollout"):
        src = {"batch_size": "rollout_batch_size"}.get(k, k)
        if src in dbg:
            ro[k] = dbg[src]
    if "global_batch_size" in dbg:
        tr["global_batch_size"] = dbg["global_batch_size"]
    if "n_samples_per_eval_prompt" in dbg:
        cfg.setdefault("logging", {})["n_samples_per_eval_prompt"] = dbg["n_samples_per_eval_prompt"]
    # A debug max_response_len below the overlong soft-window zeroes EVERY score: all
    # responses truncate, overlong shaping wipes them, all advantages are 0, and the
    # smoke "passes" having trained zero datums (measured: score_mean=+0.000 datums=0).
    # Keep the debug cap, drop the shaping — a smoke test asserts plumbing, not rewards.
    if (float(ro.get("max_response_len", 1 << 30)) <= 512
            and float((cfg.get("reward", {}) or {}).get("overlong_penalty_factor", 0.0)) > 0):
        cfg["reward"]["overlong_penalty_factor"] = 0.0
        print("[config] debug_minimal: overlong_penalty_factor -> 0 (a "
              f"{ro['max_response_len']}-token cap truncates everything; shaping would "
              "zero every advantage and the smoke would train nothing)")
    return cfg
