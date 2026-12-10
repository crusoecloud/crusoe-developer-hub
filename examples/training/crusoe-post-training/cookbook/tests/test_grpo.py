"""The recipe math. Pure functions, no service, no torch — this is what makes the SDK
worth having as a package rather than as a client stub."""

import pytest

from crusoe.post_training_cookbook import grpo


def test_group_advantages_center_within_a_group():
    rewards = [1.0, 0.0, 1.0, 0.0]
    adv = grpo.grpo_group_advantages(rewards, group_size=2, normalize_rewards=False, normalize_adv=False)
    # two groups of two, each centered on its own mean
    assert adv == pytest.approx([0.5, -0.5, 0.5, -0.5])


def test_a_group_with_no_spread_gets_zero_advantage():
    adv = grpo.grpo_group_advantages([0.7] * 4, group_size=4, normalize_rewards=False, normalize_adv=False)
    assert adv == pytest.approx([0.0] * 4)


def test_cosine_lr_warms_up_then_decays_to_the_floor():
    assert grpo.cosine_lr(0, base_lr=1e-4, min_lr=1e-5, warmup=10, decay_iters=100) < 1e-4
    assert grpo.cosine_lr(10, base_lr=1e-4, min_lr=1e-5, warmup=10, decay_iters=100) == pytest.approx(1e-4)
    assert grpo.cosine_lr(100, base_lr=1e-4, min_lr=1e-5, warmup=10, decay_iters=100) == pytest.approx(1e-5)
    # past the horizon it stays at the floor rather than going negative
    assert grpo.cosine_lr(500, base_lr=1e-4, min_lr=1e-5, warmup=10, decay_iters=100) == pytest.approx(1e-5)


def test_overlong_shaping_zeroes_truncations_and_soft_penalizes_the_tail():
    # 4000 is past the 0.8*max soft limit (3276) but stopped cleanly; 4096 hit the cap.
    shaped, metrics = grpo.shape_overlong([1.0, 1.0, 1.0], resp_lens=[100, 4000, 4096],
                                          stop_reasons=["stop", "stop", "length"],
                                          max_len=4096, factor=1.0)
    assert shaped[0] == pytest.approx(1.0)          # short and clean: untouched
    assert 0.0 < shaped[1] < 1.0                    # over the soft limit: linear penalty
    assert shaped[2] == 0.0                         # truncated: dropped from the signal
    assert metrics["reward/frac_truncated"] == pytest.approx(1 / 3)
    assert metrics["reward/frac_softpenalty"] == pytest.approx(1 / 3)


def test_overlong_shaping_is_a_no_op_at_factor_zero():
    scores = [1.0, 0.5]
    shaped, metrics = grpo.shape_overlong(scores, [9999, 9999], ["length", "length"],
                                          max_len=10, factor=0.0)
    # Shaping is still a no-op — that is what factor 0 means, and `shaped is scores` says so.
    # But MEASUREMENT is no longer coupled to it: frac_truncated is reported regardless, so
    # "how much is being cut off?" is answerable without changing the objective.
    assert shaped is scores
    assert metrics["reward/frac_truncated"] == pytest.approx(1.0)
    assert metrics["reward/frac_softpenalty"] == pytest.approx(0.0)


def _datum(advs, lps):
    import numpy as np

    from crusoe.post_training_cookbook import types
    from crusoe.post_training_cookbook.types import TensorData

    n = len(advs)
    return types.Datum(
        model_input=types.ModelInput.from_ints([1] * n),
        loss_fn_inputs={
            "target_tokens": TensorData.from_numpy(np.arange(n, dtype=np.int64)),
            "logprobs": TensorData.from_numpy(np.asarray(lps, dtype=np.float32)),
            "advantages": TensorData.from_numpy(np.asarray(advs, dtype=np.float32)),
        })


def test_kl_shaping_is_the_low_var_kl_gradient_on_response_tokens_only():
    import numpy as np

    # prompt position (adv 0) untouched; where ref == lp the shift is zero; where the
    # policy is MORE likely than the reference (lp > ref) the advantage goes DOWN.
    d = _datum([0.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -0.5, -2.0])
    ref = [None, -1.0, -1.0, -1.0, -1.0]                  # compute_logprobs layout
    kl = grpo.kl_shape_advantages([d], [ref], coef=0.5)
    adv = d.loss_fn_inputs["advantages"].to_numpy()
    assert adv[0] == 0.0 and adv[1] == pytest.approx(1.0)
    expected2 = 1.0 - 0.5 * (1.0 - np.exp(-1.0 + 0.5))
    expected3 = 1.0 - 0.5 * (1.0 - np.exp(-1.0 + 2.0))
    assert adv[2] == pytest.approx(expected2) and adv[2] < 1.0
    assert adv[3] == pytest.approx(expected3) and adv[3] > 1.0
    def k3(diff):
        return np.exp(diff) - diff - 1.0
    assert kl == pytest.approx((k3(0.0) + k3(-0.5) + k3(1.0)) / 3)


def test_kl_shaping_is_a_no_op_at_coef_zero_and_refuses_misaligned_reference():
    d = _datum([0.0, 1.0], [-1.0, -1.0])
    assert grpo.kl_shape_advantages([d], [[None, -3.0, -3.0]], coef=0.0) == 0.0
    assert list(d.loss_fn_inputs["advantages"].to_numpy()) == [0.0, 1.0]
    with pytest.raises(ValueError, match="reference returned"):
        grpo.kl_shape_advantages([d], [[None, -3.0]], coef=0.1)


def test_importance_ratio_stats_see_the_blowup_the_loss_hides():
    """A negative-advantage datum whose trainer log-probs sit 10 nats above the sampler's
    is unclipped under PPO's min() and clamped at e^10 in the loss; the
    per-datum log-ratio the head returns is where it shows. Prompt positions (adv 0) are
    excluded from the sequence mean."""
    import numpy as np

    from crusoe.post_training_cookbook.grpo import importance_ratio_stats
    from crusoe.post_training_cookbook.types import TensorData

    sane = _datum([0.0, 1.0, 1.0], [-1.0, -1.0, -0.5])
    blown = _datum([0.0, -1.0, -1.0], [-1.0, -12.0, -10.0])
    outs = [{"logprobs": TensorData.from_numpy(np.asarray([-5.0, -1.1, -0.4], np.float32))},
            {"logprobs": TensorData.from_numpy(np.asarray([-5.0, -1.0, -1.0], np.float32))}]
    m = importance_ratio_stats([sane, blown], outs, {"sequence_ratio": 1.0})
    assert m["is/seq_log_ratio:min"] == pytest.approx(0.0, abs=1e-6)   # (-0.1 + 0.1) / 2
    assert m["is/seq_log_ratio:max"] == pytest.approx(10.0)
    assert m["is/seq_log_ratio:frac_over_1"] == 0.5 and m["is/seq_log_ratio:frac_clamped"] == 0.5
    # a service that returns no per-datum outputs: nothing to report, nothing to crash on
    assert importance_ratio_stats([sane], None, {}) == {} and importance_ratio_stats([sane], [], {}) == {}
    # a datum without sampler logprobs/advantages (cross_entropy, SL) is skipped, not a KeyError
    from crusoe.post_training_cookbook import types
    ce = types.Datum(model_input=types.ModelInput.from_ints([1, 1]),
                     loss_fn_inputs={"target_tokens": TensorData.from_numpy(np.arange(2))})
    assert importance_ratio_stats([ce], [outs[0]], {}) == {}


def test_expected_loss_follows_the_ratio_mode_that_was_sent():
    """Token mode exponentiates each position's own log-ratio; sequence mode the datum mean.
    Same datum, same head output, two different expected sums."""
    import numpy as np

    from crusoe.post_training_cookbook.grpo import importance_ratio_stats
    from crusoe.post_training_cookbook.types import TensorData

    d = _datum([0.0, 1.0, 1.0], [-1.0, -1.0, -1.0])
    out = [{"logprobs": TensorData.from_numpy(np.asarray([-1.0, -0.5, -1.5], np.float32))}]
    tok = importance_ratio_stats([d], out, {})["is/loss_expected:sum"]
    seq = importance_ratio_stats([d], out, {"sequence_ratio": 1.0})["is/loss_expected:sum"]
    assert tok == pytest.approx(-(np.exp(0.5) + np.exp(-0.5)))
    assert seq == pytest.approx(-2.0)                       # mean log-ratio is 0 -> ratio 1


def _ratio_case(advs: list[float], ratios: list[float]):
    """A datum whose head logprobs sit at the given ratios over a sampler logprob of -1."""
    import numpy as np

    from crusoe.post_training_cookbook.types import TensorData

    trained = np.log(np.asarray(ratios)) - 1.0
    return _datum(advs, [-1.0] * len(advs)), {"logprobs": TensorData.from_numpy(trained.astype(np.float32))}


_BAND = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28}
# Ratios 1.5 / 0.5 on each advantage sign: the clip binds only at (A>0, r>high) and (A<0, r<low).
_BOTH_SIGNS = ([0.0, 1.0, 1.0, -1.0, -1.0], [0.01, 1.5, 0.5, 0.5, 1.5])
_ALL_HIGH = ([0.0, 1.0, 1.0], [0.01, 1.5, 1.5])
_NEAR_DEFAULT_BOUNDS = ([0.0, 1.0, -1.0], [0.01, 1.25, 0.78])


@pytest.mark.parametrize("cases, config, expected", [
    pytest.param([_BOTH_SIGNS], _BAND, 0.5, id="token-binds-on-the-pessimistic-side-only"),
    pytest.param([_BOTH_SIGNS, _ALL_HIGH], _BAND, 4 / 6, id="pooled-over-scored-positions"),
    pytest.param([_BOTH_SIGNS], _BAND | {"sequence_ratio": 1.0}, 0.0, id="sequence-ratio-inside-band"),
    pytest.param([_BOTH_SIGNS, _ALL_HIGH], _BAND | {"sequence_ratio": 1.0}, 2 / 6, id="sequence-ratio-above-band"),
    pytest.param([_NEAR_DEFAULT_BOUNDS], {"clip_low_threshold": 0.75}, 0.5, id="missing-bound-takes-ppo-default"),
    pytest.param([_BOTH_SIGNS], {}, None, id="no-threshold-sent-no-metric"),
])
def test_clip_fraction_counts_scored_positions_where_the_sent_clip_binds(cases, config, expected):
    from crusoe.post_training_cookbook.grpo import importance_ratio_stats

    datums, outs = zip(*(_ratio_case(advs, ratios) for advs, ratios in cases), strict=True)
    m = importance_ratio_stats(list(datums), list(outs), config)
    assert m.get("is/clip_fraction:mean") == pytest.approx(expected)


@pytest.mark.parametrize("token_level", [True, False])
def test_prescale_reproduces_the_loss_aggregation_modes_under_the_sum_contract(token_level):
    """The head sums -adv*ratio over every token. With ratio == 1 that sum must equal the aggregated
    loss for the same batch: token-mean = mean over all scored tokens; seq-mean-token-mean =
    mean over datums of each datum's token mean. Prompt positions (adv 0) never enter either."""
    import numpy as np

    # lengths 2 and 4 with unequal advantages so the two aggregations disagree
    short = _datum([0.0, 1.0, 1.0], [-1.0] * 3)
    long = _datum([0.0, -0.5, -0.5, -0.5, -0.5], [-1.0] * 5)
    dead = _datum([0.0, 0.0, 0.0], [-1.0] * 3)                  # a padded-in dead group
    grpo.prescale_advantages([short, long, dead], token_level)
    head_sum = sum(-d.loss_fn_inputs["advantages"].to_numpy().sum() for d in (short, long, dead))
    if token_level:
        expected = -(1.0 * 2 + (-0.5) * 4) / 6                  # token-mean
    else:
        expected = -np.mean([1.0, -0.5])                        # seq-mean-token-mean
    assert head_sum == pytest.approx(expected)
    assert not np.any(dead.loss_fn_inputs["advantages"].to_numpy())


def test_prescale_is_a_no_op_when_nothing_is_scored():
    d = _datum([0.0, 0.0], [-1.0, -1.0])
    grpo.prescale_advantages([d], token_level=False)
    assert list(d.loss_fn_inputs["advantages"].to_numpy()) == [0.0, 0.0]

# ── the grpo: block is a closed contract ──────────────────────────────────────────────────

def _honored_config() -> dict:
    return {"advantage_estimator": "grpo", "loss_mode": "gspo", "eps_clip": 0.2,
            "eps_clip_high": 0.28, "normalize_advantages": True, "rewards_normalization": False,
            "dynamic_sampling": True, "oversample_factor": 2.0, "token_level_loss": False,
            "kl_loss_coef": 0.0, "kl_loss_type": "low_var_kl"}


def test_a_config_of_honored_keys_is_accepted():
    grpo.require_honored_grpo(_honored_config())


@pytest.mark.parametrize("dead", ["use_kl_loss", "kl_coef", "entropy_coef",
                                  "recompute_old_logprobs"])
def test_a_verl_era_key_is_refused_by_name_and_says_why(dead):
    """The failure that motivated this: a run carried `use_kl_loss: true`, the driver ignored
    it, and its author believed KL was on. Now the file cannot load."""
    g = _honored_config() | {dead: True}
    with pytest.raises(ValueError) as e:
        grpo.require_honored_grpo(g)
    msg = str(e.value)
    assert dead in msg and "RETIRED" in msg
    assert "token_level_loss" in msg, "the refusal must list what IS honoured"


def test_an_unknown_key_is_refused_even_when_not_a_known_retiree():
    with pytest.raises(ValueError, match="not_a_thing"):
        grpo.require_honored_grpo(_honored_config() | {"not_a_thing": 1})


def test_only_the_clipped_surrogate_loss_fn_is_accepted():
    grpo.require_honored_grpo(_honored_config() | {"loss_fn": "ppo"})
    with pytest.raises(ValueError, match="cispo"):
        grpo.require_honored_grpo(_honored_config() | {"loss_fn": "cispo"})


@pytest.mark.parametrize("g, config", [
    pytest.param({}, {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}, id="defaults-eps-0.2"),
    pytest.param({"eps_clip": 0.1}, {"clip_low_threshold": 0.9, "clip_high_threshold": 1.1},
                 id="high-defaults-to-low"),
    pytest.param({"eps_clip": 0.2, "eps_clip_high": 0.28, "loss_mode": "gspo"},
                 {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28, "sequence_ratio": 1.0},
                 id="dapo-gspo"),
])
def test_the_head_objective_is_ppo_with_absolute_thresholds(g, config):
    loss_fn, sent = grpo.head_objective(g)
    assert loss_fn == "ppo"
    assert sent == pytest.approx(config)


def test_the_retired_set_and_the_honored_set_are_disjoint():
    assert not set(grpo.RETIRED_GRPO_KEYS) & set(grpo.HONORED_GRPO_KEYS)


def test_the_honored_set_is_exactly_what_the_driver_reads():
    """Derived from the driver's own `g.get(...)` reads, so the contract cannot drift from
    the code: a new read without a HONORED entry fails here, and so does a stale entry."""
    import ast
    import pathlib

    package = pathlib.Path(grpo.__file__).parent
    src = "\n".join((package / name).read_text() for name in ("training.py", "grpo.py"))
    read: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get" and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "g" and node.args
                and isinstance(node.args[0], ast.Constant)):
            read.add(node.args[0].value)
    assert read, "could not find the driver's grpo reads"
    assert read == set(grpo.HONORED_GRPO_KEYS), (
        f"driver reads {sorted(read)} vs honoured {sorted(grpo.HONORED_GRPO_KEYS)}")


# ── the prescale is a MEAN under the head's SUM contract, whichever mean is chosen ───────

def _datums(scored_lens: list[int], adv: float = 2.0):
    import numpy as np

    from crusoe.post_training_cookbook import types
    from crusoe.post_training_cookbook.types import TensorData

    out = []
    for n in scored_lens:
        # 3 prompt positions (advantage 0 — masked), then n scored positions
        a = np.asarray([0.0] * 3 + [adv] * n, dtype=np.float32)
        out.append(types.Datum(
            model_input=types.ModelInput.from_ints([1] * (3 + n)),
            loss_fn_inputs={"advantages": TensorData.from_numpy(a)}))
    return out


def _adv(d):
    return d.loss_fn_inputs["advantages"].to_numpy()


def test_token_mean_prescale_divides_by_total_scored_tokens():
    ds = _datums([4, 6])
    grpo.prescale_advantages(ds, token_level=True)
    for d in ds:
        a = _adv(d)
        assert a[:3].tolist() == [0.0, 0.0, 0.0]
        assert a[3:] == pytest.approx(2.0 / 10)
    # summing advantage*1 over the batch equals the batch-mean of advantage: a MEAN
    assert sum(_adv(d).sum() for d in ds) == pytest.approx(2.0)


def test_seq_mean_prescale_divides_by_n_seqs_times_own_length():
    """`token_level_loss: false` used to mean NO scaling — a raw sum. It is now
    seq-mean-token-mean: each sequence contributes its mean, sequences are averaged."""
    ds = _datums([4, 6])
    grpo.prescale_advantages(ds, token_level=False)
    assert _adv(ds[0])[3:] == pytest.approx(2.0 / (2 * 4))
    assert _adv(ds[1])[3:] == pytest.approx(2.0 / (2 * 6))
    assert sum(_adv(d).sum() for d in ds) == pytest.approx(2.0)


def test_both_means_are_far_from_the_raw_sum():
    """The regression this guards: with a raw sum, the batch gradient scales with tokens."""
    raw = sum(_adv(d).sum() for d in _datums([40, 60]))
    for tl in (True, False):
        ds = _datums([40, 60])
        grpo.prescale_advantages(ds, token_level=tl)
        assert sum(_adv(d).sum() for d in ds) == pytest.approx(2.0)
    assert raw == pytest.approx(200.0)


def test_prescale_is_padding_invariant_and_skips_all_masked_datums():
    """An all-masked datum — a dp pad row, or a group dynamic sampling emptied — must not
    dilute the mean. The seq-mean divides by the number of SCORED datums, so appending one
    changes nothing about the datums that were scored."""
    ds = _datums([5])
    grpo.prescale_advantages(ds, token_level=False)
    alone = _adv(ds[0])[3:].copy()

    ds = _datums([5]) + _datums([0])       # second datum: prompt only, nothing scored
    grpo.prescale_advantages(ds, token_level=False)
    assert _adv(ds[0])[3:] == pytest.approx(2.0 / (1 * 5))
    assert _adv(ds[0])[3:] == pytest.approx(alone)
    assert _adv(ds[1]).sum() == 0.0


def test_prescale_needs_no_torch(monkeypatch):
    """The client venv has no torch. The prescale must not import it."""
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)   # import torch -> ImportError
    ds = _datums([3, 3])
    grpo.prescale_advantages(ds, token_level=True)
    assert _adv(ds[0])[3:] == pytest.approx(2.0 / 6)


class TestStopTokenIdsReachBothPaths:
    """`rollout.stop_token_ids` must reach the ROLLOUTS and the EVALUATOR.

    Before this key existed there was no way to send any stop at all: the driver calls
    `Schedules.sampling(step)` with no stop argument and `Renderer.stop_sequences()` returns `[]`
    hardcoded, so `SamplingParams.stop` was None on every rollout and every eval. On Gemma-4 that
    meant rollouts ran to the response cap — measured 0.859 truncation, which one knob took to
    0.053 with `score_mean` rising 0.0143 -> 0.2168 on the same recipe and fleet.

    The evaluator builds its params through the SAME constructor with `stop=[]`, which is why the
    key is read in `sampling_params` and not in `Schedules.sampling`. A refactor that moves it
    into the schedule would silently drop the eval path and nothing else would notice; that is
    what the second test guards.
    """

    @staticmethod
    def _cfg(**rollout):
        base = {"top_p": 1.0, "top_k": -1}
        base.update(rollout)
        return {"rollout": base}

    def test_absent_key_sends_no_stop(self):
        from crusoe.post_training_cookbook.grpo import sampling_params

        assert sampling_params(self._cfg(), 0.5, 128, []).stop is None

    def test_ids_ride_on_stop_for_the_rollout_path(self):
        from crusoe.post_training_cookbook.grpo import sampling_params

        p = sampling_params(self._cfg(stop_token_ids=[106, 1]), 0.5, 128, [])
        assert p.stop == [106, 1]

    def test_ids_reach_the_EVALUATOR_which_passes_stop_empty(self):
        """The eval path's only difference is `stop=[]` — the ids must still arrive."""
        from crusoe.post_training_cookbook.grpo import sampling_params

        assert sampling_params(self._cfg(stop_token_ids=[106, 1]), 0.5, 128, []).stop == [106, 1]

    def test_string_stops_and_id_stops_CANNOT_coexist(self):
        """`SamplingParams.stop` is `str | Sequence[str] | Sequence[int] | None` — HOMOGENEOUS.

        A mixed list is rejected by the wire type, so combining the two must fail loudly here
        rather than build an object the service refuses. An earlier version of this code
        concatenated them and CI caught it.
        """
        import pytest as _pytest

        from crusoe.post_training_cookbook.grpo import sampling_params

        with _pytest.raises(ValueError, match="never mixed"):
            sampling_params(self._cfg(stop_token_ids=[106]), 0.5, 128, ["</answer>"])

    def test_string_stops_alone_still_work(self):
        from crusoe.post_training_cookbook.grpo import sampling_params

        assert sampling_params(self._cfg(), 0.5, 128, ["</answer>"]).stop == ["</answer>"]

    def test_ids_are_coerced_to_int(self):
        """YAML can hand back strings; the sampler indexes a vocab with them."""
        from crusoe.post_training_cookbook.grpo import sampling_params

        p = sampling_params(self._cfg(stop_token_ids=["106", 1]), 0.5, 128, [])
        assert p.stop == [106, 1]
        assert all(isinstance(t, int) for t in p.stop)
