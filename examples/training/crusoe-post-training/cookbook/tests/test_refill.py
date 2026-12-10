"""grpo.dynamic_sampling_refill through refill_live_groups, with a fake sampling round."""

import pytest

from crusoe.post_training_cookbook.refill import (
    MAX_REFILL_ROUNDS,
    GroupPool,
    RefillPolicy,
    ScoredPool,
    live_groups,
    refill_live_groups,
    select_live_first,
)

GROUP_SIZE = 2
BATCH_SIZE = 3
LIVE = (0.0, 1.0)
DEAD = (1.0, 1.0)


def pool_of(groups: list[tuple[float, float]]) -> GroupPool:
    """Groups of GROUP_SIZE scores, each carried in its sample's detail as the training loop's det is."""
    det = [{"score": score} for group in groups for score in group]
    prompts = [f"p{i}" for i in range(len(groups))]
    texts = [f"p{i}/{j}" for i in range(len(groups)) for j in range(GROUP_SIZE)]
    return GroupPool(prompts, list(groups), [None] * len(det), texts, det, GROUP_SIZE)


def scored(pool: GroupPool) -> tuple[list[float], list[float]]:
    return [d["score"] for d in pool.det], [1.0] * len(pool.det)


class FakeSampler:
    """Each round returns the next scripted batch of groups and counts the calls."""

    def __init__(self, rounds: list[list[tuple[float, float]]]):
        self.rounds, self.calls = rounds, 0

    def draw_round(self) -> GroupPool:
        batch = self.rounds[min(self.calls, len(self.rounds) - 1)]
        self.calls += 1
        return pool_of(batch)


@pytest.mark.parametrize("first, rounds, want_rounds, want_filled", [
    pytest.param([LIVE, DEAD, DEAD], [[LIVE, LIVE, DEAD]], 1, True, id="refill-reaches-bs"),
    pytest.param([LIVE, LIVE, LIVE], [[LIVE]], 0, True, id="already-full-samples-nothing"),
    pytest.param([LIVE, DEAD, DEAD], [[DEAD, DEAD]], MAX_REFILL_ROUNDS, False,
                 id="cap-hit-falls-back-to-padding"),
])
def test_refill_samples_until_the_batch_holds_bs_live_groups(first, rounds, want_rounds, want_filled):
    sampler = FakeSampler(rounds)
    outcome = refill_live_groups(pool_of(first), sampler.draw_round, RefillPolicy(BATCH_SIZE, scored))
    live = live_groups(*scored(outcome.pool), GROUP_SIZE)
    assert (outcome.rounds, outcome.filled, sampler.calls) == (want_rounds, want_filled, want_rounds)
    assert (len(live) >= BATCH_SIZE) == want_filled
    assert outcome.pool.prompts[:len(first)] == pool_of(first).prompts  # the first round's groups stay first


def test_refill_off_leaves_the_live_first_padding_unchanged():
    """Setting off: no resampling; selection is live groups first, dead ones padded in after."""
    base = pool_of([DEAD, LIVE, DEAD, LIVE])
    seqs = [f"s{i}" for i in range(len(base.det))]
    pool = GroupPool(base.prompts, ["r0", "r1", "r2", "r3"], seqs, base.texts, base.det, GROUP_SIZE)
    scores, valid = scored(pool)
    valid[1] = 0.0  # a masked sample in dead group 0, which is kept as padding
    selection = select_live_first(ScoredPool(pool, scores, valid), BATCH_SIZE)
    kept = selection.kept
    assert (kept.pool.prompts, selection.live_count) == (["p1", "p3", "p0"], 2)
    assert kept.pool.res == ["r1", "r3", "r0"]
    # every per-sample array moves with its group
    assert kept.pool.texts == ["p1/0", "p1/1", "p3/0", "p3/1", "p0/0", "p0/1"]
    assert kept.pool.seqs == ["s2", "s3", "s6", "s7", "s0", "s1"]
    assert kept.scores == [d["score"] for d in kept.pool.det] == [0.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    assert kept.valid == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]


def test_a_masked_sample_does_not_make_a_group_live():
    """A zero-filled (timed-out) sample is masked out of the spread, as the loop's valid mask does."""
    assert live_groups([0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0], GROUP_SIZE) == []
