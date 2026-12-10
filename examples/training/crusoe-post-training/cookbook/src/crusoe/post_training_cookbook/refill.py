"""Dynamic-sampling refill: sample fresh prompt groups until a batch holds `batch_size` live groups, as miles'
dynamic sampling does (`grpo.dynamic_sampling_refill`, off by default)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np

# Extra sampling rounds before the batch falls back to padding with dead groups.
MAX_REFILL_ROUNDS = 4
# A group whose valid scores spread less than this has one score: zero advantage, no signal.
LIVE_STD_FLOOR = 1e-9


@dataclasses.dataclass(frozen=True)
class GroupPool:
    """One batch's scored rollouts: `prompts` and `res` per group, the rest per sample."""

    prompts: list
    res: list
    seqs: list
    texts: list
    det: list
    group_size: int

    def extended(self, other: GroupPool) -> GroupPool:
        return GroupPool(self.prompts + other.prompts, self.res + other.res, self.seqs + other.seqs,
                         self.texts + other.texts, self.det + other.det, self.group_size)


@dataclasses.dataclass(frozen=True)
class RefillPolicy:
    """`score` maps a pool to its per-sample (shaped scores, valid mask), the inputs liveness reads."""

    batch_size: int
    score: Callable[[GroupPool], tuple[list[float], list[float]]]
    max_rounds: int = MAX_REFILL_ROUNDS


@dataclasses.dataclass(frozen=True)
class RefillOutcome:
    pool: GroupPool
    rounds: int
    filled: bool


def live_groups(scores: list[float], valid: list[float], group_size: int) -> list[int]:
    """Indices of groups whose valid scores differ (std over valid entries only, at least two of them)."""
    by_group = np.asarray(scores, dtype=float).reshape(-1, group_size)
    valid_by_group = np.asarray(valid, dtype=float).reshape(-1, group_size)
    live = []
    for index, (group, mask) in enumerate(zip(by_group, valid_by_group, strict=True)):
        kept = group[mask > 0]
        if kept.size >= 2 and float(kept.std()) > LIVE_STD_FLOOR:
            live.append(index)
    return live


@dataclasses.dataclass(frozen=True)
class ScoredPool:
    """A pool with its per-sample shaped scores and valid mask."""

    pool: GroupPool
    scores: list[float]
    valid: list[float]


@dataclasses.dataclass(frozen=True)
class LiveFirstSelection:
    kept: ScoredPool
    live_count: int


def select_live_first(scored: ScoredPool, batch_size: int) -> LiveFirstSelection:
    """Keep `batch_size` groups, live ones first and dead ones padded after, in their pool order."""
    group_size = scored.pool.group_size
    live = live_groups(scored.scores, scored.valid, group_size)
    live_set = set(live)
    dead = [i for i in range(len(scored.scores) // group_size) if i not in live_set]
    keep = (live + dead)[:batch_size]
    flat = [group * group_size + sample for group in keep for sample in range(group_size)]

    def per_sample(values: list) -> list:
        return [values[k] for k in flat]

    # Every per-sample array moves with its group: the response dump reads seqs, texts and det.
    pool = scored.pool
    kept_pool = GroupPool([pool.prompts[i] for i in keep], [pool.res[i] for i in keep], per_sample(pool.seqs),
                          per_sample(pool.texts), per_sample(pool.det), group_size)
    kept = ScoredPool(kept_pool, per_sample(scored.scores), per_sample(scored.valid))
    return LiveFirstSelection(kept, len(live))


def refill_live_groups(
    pool: GroupPool, draw_round: Callable[[], GroupPool], policy: RefillPolicy
) -> RefillOutcome:
    """Append freshly sampled rounds until `policy.batch_size` groups are live or `policy.max_rounds` ran."""
    rounds = 0
    while _live_count(pool, policy) < policy.batch_size and rounds < policy.max_rounds:
        pool = pool.extended(draw_round())
        rounds += 1
    return RefillOutcome(pool, rounds, _live_count(pool, policy) >= policy.batch_size)


def _live_count(pool: GroupPool, policy: RefillPolicy) -> int:
    scores, valid = policy.score(pool)
    return len(live_groups(scores, valid, pool.group_size))
