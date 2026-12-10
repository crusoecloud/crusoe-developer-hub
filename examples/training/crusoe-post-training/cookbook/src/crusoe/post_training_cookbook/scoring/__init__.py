"""The code reward: how to grade one response, and how to fan that out.

    sandbox.py      the resource-limited (NOT isolated) subprocess runner; limits per call from SANDBOX_*
    reward.py       extract_code / parse_test_cases / eval_one — the scoring logic
    adapter.py      compute_score(data_source, solution_str, ground_truth) — the entry point
    batch.py        score_one (the one normalize step), score_responses (local thread pool),
                    reward_env (recipe `reward:` -> the env the scorer reads)
    distributed.py  DistributedReward — ray fan-out or thread pool, with background pre-scoring
    shard.py        the ray task / actor bodies, imported BY WORKERS by module reference

Vendored rather than imported from the repo root so the package has no first-party
dependency outside itself. Only the grading half is exported here; the fan-out half is
imported by path so a ray worker importing `scoring.shard` never sees the driver.
"""
from .adapter import compute_score  # noqa: F401
from .batch import score_responses  # noqa: F401

__all__ = ["compute_score", "score_responses"]
