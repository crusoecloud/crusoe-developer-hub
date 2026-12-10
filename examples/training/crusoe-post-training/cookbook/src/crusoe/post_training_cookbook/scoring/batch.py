"""Thread-pooled batch scoring — the local (non-ray) reward path — and `score_one`, the
one score-normalize step every path (this pool, shard.py's ray task and actor) goes through."""
from __future__ import annotations

import os

from .ifeval import UnscoreableConstraint

# recipe `reward:` key -> the env var adapter.py / sandbox.py read (per call, so exporting
# them at any point before scoring is enough — on this path, in this process)
#
# `kind` rides this table rather than being threaded as a parameter, and that is deliberate.
# Every scoring path already receives this dict and already exports it before importing the
# scorer: the EVAL path through `score_responses` below, and the three TRAINING paths through
# shard.py (its ray task, its persistent actor, and the local pool). A parameter would mean
# four signatures to keep in step, and the defect this key exists to prevent was exactly a
# value that reached one path and not another — `reward.kind` never arrived at the shard, so
# a non-code task scored 0 on every training response while the evaluator scored it correctly.
_REWARD_ENV = {"max_test_cases": "REWARD_MAX_TEST_CASES", "cpu_timeout_sec": "SANDBOX_CPU_SEC",
               "wall_timeout_sec": "SANDBOX_TIMEOUT", "mem_mb": "SANDBOX_MEM_MB",
               "nproc": "SANDBOX_NPROC", "kind": "REWARD_KIND"}

ZERO = {"score": 0.0, "solved": 0.0}


def reward_env(cfg: dict) -> dict[str, str]:
    """Every sandbox limit the recipe's `reward:` block sets, as the env the scorer reads.
    Keys absent from the recipe are left to the scorer's own defaults — the recipe is the
    single source of truth, so a `reward.mem_mb` that nothing exported would be dead config."""
    rw = cfg.get("reward", {}) or {}
    return {env: str(rw[k]) for k, env in _REWARD_ENV.items() if k in rw}


def export_reward_env(env: dict) -> None:
    """Put the recipe's limits in force for this process (the recipe wins over a stale shell)."""
    for k, v in env.items():
        os.environ[k] = str(v)


def score_one(fn, resp: str, gt: str) -> dict:
    """compute_score with the contract every caller relies on: always a dict with `score`
    and `solved`, a crashed scorer scoring 0 rather than killing the batch.

    WHICH scorer is `reward.kind`, read from the env every caller has already exported (see
    `_REWARD_ENV`). Absent — which is every recipe that predates the key — it is `code`, so
    the code lane's behaviour is unchanged."""
    try:
        r = fn(data_source=os.environ.get("REWARD_KIND", "code"),
               solution_str=resp, ground_truth=gt)
    except UnscoreableConstraint:
        # THE SAME ARGUMENT AS THE ImportError CLAUSE BELOW, AND IT WAS MISSING. ifeval raises
        # this when the selected registry has no checker for a constraint id, documented there as
        # "Refused, never scored zero" -- because IFEval reward is `all(...)` over the row's
        # constraints, so an unknown id that scores 0 makes the row permanently unsatisfiable and
        # the policy learns against a target it cannot reach. It is a RuntimeError subclass, so
        # before this clause it fell into the bare `except Exception` below and was converted into
        # exactly the silent zero the raise exists to prevent -- on every affected row, with
        # nothing in the logs. A registry mismatch is a fact about the RUN, not about one sample.
        raise
    except ImportError:
        # NOT swallowed, and the distinction is the whole point of the two clauses. A crashed
        # sandbox is a fact about ONE sample and scores 0; a grader that will not import is a
        # fact about the RUN and must stop it. `ifeval._registry` raises ImportError precisely
        # so a missing language detector cannot read as every language constraint being
        # violated — catching it here would hand that refusal straight back as the 0 it
        # exists to prevent, on every sample, silently.
        raise
    except Exception:  # noqa: BLE001
        return dict(ZERO)
    return r if isinstance(r, dict) else {"score": float(r), "solved": float(r >= 1.0)}


def score_responses(cfg: dict, prompts, responses, ground_truths, detail: bool = False):
    """Reuse adapter.compute_score. Model-agnostic, and task-agnostic via `reward.kind`.

    detail=False → list[float] of shaped scores (training path).
    detail=True  → list[dict] with score/solved/... (eval path needs the binary `solved` = pass@1).
    Scored concurrently: the CODE reward is subprocess-bound, so a thread pool keeps it off the
    critical path (adapter/sandbox size their limits from the REWARD_* / SANDBOX_* env vars).
    `ifeval` needs none of that — its constraint checks are pure python and run in microseconds —
    but it shares the pool rather than growing a second path.
    """
    import concurrent.futures
    export_reward_env(reward_env(cfg))
    from .adapter import compute_score

    workers = int((cfg.get("reward", {}) or {}).get("num_workers", 64))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, 256))) as ex:
        outs = list(ex.map(lambda a: score_one(compute_score, *a),
                           zip(responses, ground_truths, strict=True)))
    return outs if detail else [o.get("score", 0.0) for o in outs]
