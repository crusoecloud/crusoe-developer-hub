"""Dependency-free sandbox-reward shard for DistributedReward's ray fan-out.

Imported BY MODULE REFERENCE on the ray worker, never through the package surface: the
`crusoe.post_training_cookbook` exports are lazy (PEP 562) so this import does not drag the
crusoe-post-training SDK — head-node-only — onto every worker. It needs nothing but `.scoring`, and the
package is pip-installed on every worker, so the imports below are plain absolute ones —
no sys.path edits (the old package-dir insert shadowed stdlib `types` on every worker).
"""
from __future__ import annotations

from crusoe.post_training_cookbook.scoring.batch import export_reward_env, score_one


def score_shard(reward_env: dict, texts: list, gts: list) -> list:
    """Score one contiguous chunk in a fresh ray task. Env knobs are set BEFORE the reward
    import so a worker that has never scored reads the recipe's limits, not the defaults."""
    export_reward_env(reward_env)
    from crusoe.post_training_cookbook.scoring import compute_score

    return [score_one(compute_score, resp, gt) for resp, gt in zip(texts, gts, strict=True)]


class ScorerActorImpl:
    """Persistent scorer — lives for the whole run inside a ray actor process, so the
    compute_score import (and every warm cache behind it) is paid ONCE, not per step.
    Plain class here; scoring.distributed wraps it with ray.remote(num_cpus=1)."""

    def __init__(self, reward_env: dict):
        export_reward_env(reward_env)
        from crusoe.post_training_cookbook.scoring import compute_score
        self._score = compute_score

    def score(self, texts: list, gts: list) -> list:
        return [score_one(self._score, resp, gt) for resp, gt in zip(texts, gts, strict=True)]

    def ping(self) -> bool:
        return True
