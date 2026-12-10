"""GRPO recipe math: schedules, advantages, reward shaping, datum layout.

Pure functions, no cluster and no SDK client — everything here is the *recipe*, kept
identical to the baselines it is compared against, so comparisons stay apples-to-apples. Heavy imports
(torch, the SDK's types) are function-local to keep this importable on a CPU-only box.
"""
from __future__ import annotations

import math

_WARNED: set[str] = set()

# The `grpo:` keys this driver actually reads, and therefore the ONLY ones a config may carry.
#
# WHY A CLOSED SET. The recipe used to run inside an in-process trainer, where `use_kl_loss`,
# `entropy_coef` and `recompute_old_logprobs` were real. Over the wire the head honours
# the clip thresholds and the sequence ratio and nothing else. A config that still carries an in-process-era
# key is not wrong history, but a driver that ACCEPTS one silently trains a different
# objective than the one the author reads off the file. That happened: a run carrying
# `use_kl_loss: true` was believed to have KL. So unknown keys are refused by name, before
# any GPU is touched.
HONORED_GRPO_KEYS: dict[str, str] = {
    "advantage_estimator": "must be `grpo`; the only estimator this driver implements",
    "loss_fn": "importance_sampling | ppo: both name the clipped surrogate, sent to the head as ppo",
    "loss_mode": "token | gspo | sequence; gspo and sequence send loss_fn_config.sequence_ratio=1",
    "eps_clip": "lower clip epsilon: head clip_low_threshold = 1 - eps_clip (default 0.2)",
    "eps_clip_high": "upper clip epsilon: head clip_high_threshold = 1 + eps_clip_high (default eps_clip)",
    "normalize_advantages": "client-side: z-normalise advantages within a group",
    "rewards_normalization": "client-side: z-normalise rewards within a group",
    "dynamic_sampling": "client-side: oversample prompts and drop all-same-score groups",
    "oversample_factor": "client-side: how much to oversample under dynamic_sampling",
    "dynamic_sampling_refill": "client-side, opt-in: resample until bs groups are live, as miles does",
    "token_level_loss": "client-side prescale: true = token-mean, false = seq-mean-token-mean",
    "kl_loss_coef": "client-side KL to the base policy; 0 (the default) turns it off",
    "kl_loss_type": "client-side KL estimator; only `low_var_kl` is implemented",
}
# Keys that were real in the in-process driver and are DEAD on the wire. Named so the
# refusal can say what happened to them rather than just "unknown".
RETIRED_GRPO_KEYS: dict[str, str] = {
    "use_kl_loss": "the head has no reference forward, so there is no head-side KL to switch "
                   "on. The driver does KL client-side instead: set kl_loss_coef > 0",
    "kl_coef": "reward-side KL penalty; not implemented on the head",
    "entropy_coef": "the head's losses carry no entropy bonus",
    "recompute_old_logprobs": "the head always uses the sampler's logprobs as `old`",
}


#: The `grpo.loss_fn` values this driver runs; both name the PPO-clipped surrogate, which the head calls ppo.
CLIPPED_SURROGATE_LOSS_FNS = ("importance_sampling", "ppo")
HEAD_LOSS_FN = "ppo"
DEFAULT_EPS_CLIP = 0.2
#: ppo's own per-bound defaults on the service, for a config that names only one bound.
PPO_DEFAULT_CLIP_LOW_THRESHOLD = 0.8
PPO_DEFAULT_CLIP_HIGH_THRESHOLD = 1.2
CLIP_THRESHOLD_KEYS = frozenset({"clip_low_threshold", "clip_high_threshold"})
SEQUENCE_LOSS_MODES = ("gspo", "sequence")


def head_objective(g: dict) -> tuple[str, dict[str, float]]:
    """The `grpo:` block as the head's (loss_fn, loss_fn_config): the clip epsilons become the
    absolute bounds 1 - eps_clip / 1 + eps_clip_high."""
    eps_low = float(g.get("eps_clip", DEFAULT_EPS_CLIP))
    eps_high = float(g.get("eps_clip_high", eps_low))
    config = {"clip_low_threshold": 1.0 - eps_low, "clip_high_threshold": 1.0 + eps_high}
    if str(g.get("loss_mode", "token")) in SEQUENCE_LOSS_MODES:
        config["sequence_ratio"] = 1.0
    return HEAD_LOSS_FN, config


def require_honored_grpo(g: dict) -> None:
    """Refuse a `grpo:` block carrying keys this driver does not read.

    Mirrors the head's own `require_honored_loss_config`: the failure is a named list at
    config-load time, not a silently different objective at step 1.
    """
    unknown = sorted(set(g) - set(HONORED_GRPO_KEYS))
    if not unknown:
        if str(g.get("advantage_estimator", "grpo")) != "grpo":
            raise ValueError(f"grpo.advantage_estimator={g['advantage_estimator']!r}: this "
                             "driver implements only `grpo`")
        if str(g.get("loss_fn", CLIPPED_SURROGATE_LOSS_FNS[0])) not in CLIPPED_SURROGATE_LOSS_FNS:
            raise ValueError(f"grpo.loss_fn={g['loss_fn']!r}: this driver runs only the clipped "
                             f"surrogate, named {' or '.join(CLIPPED_SURROGATE_LOSS_FNS)}")
        return
    lines = []
    for k in unknown:
        why = RETIRED_GRPO_KEYS.get(k)
        lines.append(f"  {k}: " + (f"RETIRED — {why}" if why else "not a key this driver reads"))
    raise ValueError(
        "grpo: carries keys this driver does not honour, so the run would not train the "
        "objective the file describes:\n" + "\n".join(lines)
        + "\nRemove them. Honoured keys: " + ", ".join(sorted(HONORED_GRPO_KEYS)))


def _accepted(cls, **kwargs) -> dict:
    """Drop kwargs `cls` doesn't declare (pydantic v2 / dataclass / signature), warning once.

    The SDK's types are versioned server-side contracts (AdamParams gained/lost fields
    between releases). A driver must not die on a minor skew — it reports what it could
    not set instead.
    """
    import dataclasses
    import inspect

    fields: set[str] | None = None
    if hasattr(cls, "model_fields"):                      # pydantic v2
        fields = set(cls.model_fields)
    elif hasattr(cls, "__fields__"):                      # pydantic v1
        fields = set(cls.__fields__)
    elif dataclasses.is_dataclass(cls):
        fields = {f.name for f in dataclasses.fields(cls)}
    else:
        try:
            params = inspect.signature(cls).parameters
        except (TypeError, ValueError):
            return kwargs
        # a **kwargs catch-all accepts anything — filtering against the NAMED params only
        # would silently swallow real arguments (ServiceClient's documented signature is
        # (user_metadata=None, project_id=None, **kwargs), so api_key/base_url live in the
        # catch-all and must be passed through).
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kwargs
        fields = set(params)
    dropped = sorted(k for k in kwargs if k not in fields)
    key = f"{getattr(cls, '__name__', cls)}:{','.join(dropped)}"
    if dropped and key not in _WARNED:
        _WARNED.add(key)
        print(f"[sdk] {getattr(cls, '__name__', cls)} does not accept {dropped} "
              f"in this SDK version — NOT applied (recipe divergence)")
    return {k: v for k, v in kwargs.items() if k in fields}


def cosine_lr(step: int, base_lr: float, min_lr: float, warmup: int, decay_iters: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if step >= decay_iters:
        return min_lr
    prog = (step - warmup) / max(1, decay_iters - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


class Schedules:
    """All per-step schedule math (lr / SamplingParams), resolved once from the config. Lives
    with the schedule functions it wraps rather than in a re-export layer. There is no
    temperature schedule: the head trains its forward at 1.0 by contract (it refuses a
    `temperature` loss key), so rollouts sample at exactly the recipe's pinned 1.0 every step
    — config.validate_recipe refuses anything else, and the decay knobs no longer exist."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        o, ro = cfg["optimizer"], cfg["rollout"]
        self.base_lr = float(o["lr"])
        self.min_lr = float(o.get("min_lr", self.base_lr * float(o.get("min_lr_ratio", 0.1))))
        self.warmup = int(o.get("lr_warmup_iters", 0))
        self.decay_iters = int(o.get("lr_decay_iters", ro["num_rollout"]))
        self.temperature = float(ro["temperature"])

    def lr(self, step: int) -> float:
        return cosine_lr(step, self.base_lr, self.min_lr, self.warmup, self.decay_iters)

    def sampling(self, step: int, stop: list | None = None):
        """SamplingParams for training rollouts (constant temperature; `step` kept for the lr-like
        call shape)."""
        return sampling_params(self.cfg, self.temperature,
                               int(self.cfg["rollout"]["max_response_len"]), stop or [])


def grpo_group_advantages(rewards, group_size: int, normalize_rewards: bool, normalize_adv: bool,
                          valid=None):
    """rewards: 1-D of length (num_prompts * group_size), grouped contiguously. Returns
    per-sample scalar advantages A_i = r_i - mean_group, standardized by the group std
    when `normalize_adv` (the GRPO default in every shipped config).

    `valid` (same shape, 1.0/0.0) masks samples whose reward is UNKNOWN — reward-scoring
    zero-filled groups, not wrong answers. Masked samples get advantage 0 exactly (build_datums
    then drops them), and the group mean/std are computed over valid entries only:
    scoring a timeout as 0.0 inside a solved group used to hand a correct trajectory a
    large negative advantage, and zero-filling a dead group manufactured std that
    dynamic_sampling read as liveness.

    HISTORY: the normalize_adv branch was
    `adv / denom if normalize_adv else adv / denom` — both branches identical, so every run
    standardized regardless of config. The flag now works, and the shipped configs say
    normalize_advantages: true to PRESERVE the de-facto recipe every baseline was
    measured under; flipping a config to false is a deliberate ablation from here on."""
    # numpy, not torch: this is the CLIENT side of the wire (the slim driver env has no
    # torch by design). float32 throughout, bit-compatible with the torch original.
    import numpy as np

    r = np.asarray(rewards, dtype=np.float32)
    v = (np.ones_like(r) if valid is None
         else np.asarray(valid, dtype=np.float32))
    if normalize_rewards:
        vr = r[v > 0]
        if vr.size:
            # ddof=1 = torch.std's unbiased default, which the original used
            r = (r - vr.mean()) / (vr.std(ddof=1) + 1e-6)
    r = r.reshape(-1, group_size)
    v = v.reshape(-1, group_size)
    n_valid = np.clip(v.sum(axis=1, keepdims=True), 1.0, None)
    mean = (r * v).sum(axis=1, keepdims=True) / n_valid
    adv = (r - mean) * v                                   # masked rows -> exactly 0
    if normalize_adv:
        # UNBIASED (n-1) variance, matching torch.std's default — the estimator every
        # baseline was standardized with; population variance would shift scale ~5% at n=10
        var = ((r - mean) ** 2 * v).sum(axis=1, keepdims=True) / np.clip(n_valid - 1.0, 1.0, None)
        adv = adv / (np.sqrt(var) + 1e-6)
    # a group with <2 valid samples has no within-group signal — zero it entirely
    adv = np.where(n_valid >= 2, adv, np.zeros_like(adv))
    return adv.reshape(-1)


def _stop_field(stop: list[str], stop_token_ids) -> list[str] | list[int] | None:
    """Build `SamplingParams.stop`, which is typed `str | Sequence[str] | Sequence[int] | None`.

    HOMOGENEOUS or nothing: a mixed list of strings and ids is rejected by the wire type, so the
    two cannot be sent together and there is no partitioning to do on this side. In practice only
    one is ever set — `Renderer.stop_sequences()` returns `[]` hardcoded, so `stop` is empty on
    every call the driver and the evaluator make today.
    """
    ids = [int(t) for t in (stop_token_ids or [])]
    if stop and ids:
        raise ValueError(
            "rollout.stop_token_ids cannot be combined with string stop sequences: "
            "SamplingParams.stop is Sequence[str] OR Sequence[int], never mixed. "
            f"got stop={list(stop)!r} and stop_token_ids={ids!r}"
        )
    return ids or (list(stop) or None)


def sampling_params(cfg: dict, temp: float, max_tokens: int, stop: list[str]):
    from . import types

    ro = cfg["rollout"]
    return types.SamplingParams(**_accepted(
        types.SamplingParams,
        max_tokens=int(max_tokens),
        temperature=float(temp),
        top_p=float(ro.get("top_p", 1.0)),
        top_k=int(ro.get("top_k", -1)),
        # rollout.stop_token_ids: end-of-turn ids the CHAT TEMPLATE emits but the base
        # checkpoint's generation_config does not list as eos. Without them a Gemma-4
        # rollout runs to the cap. MEASURED on 26B-A4B base, same recipe and fleet, one
        # knob: frac_truncated 0.859 -> 0.053 and score_mean 0.0143 -> 0.2168, with mean
        # response 463 tokens of a 4096 cap. Ints ride on `stop`; the service's sampler
        # moves them onto stop token ids and leaves strings on `stop`, so no tokenizer is needed
        # here.
        # APPLIED HERE, not in Schedules.sampling, so the EVALUATOR gets them too — it
        # builds its params through this same constructor with stop=[]. Renderer.
        # stop_sequences() returns [] hardcoded, so before this a recipe had no way to
        # send any stop at all and every rollout AND every eval sent stop=None.
        stop=_stop_field(stop, ro.get("stop_token_ids")),
    ))


def shape_overlong(scores: list[float], resp_lens: list[int], stop_reasons: list[str],
                   max_len: int, factor: float) -> tuple[list[float], dict[str, float]]:
    """DAPO overlong reward shaping, applied by the driver rather than the scorer: the SDK
    returns ``SampledSequence.stop_reason`` ('length' = hit the cap = truncated), so
    truncation is known exactly instead of inferred from a length proxy.

        truncated                    -> score 0.0 (drop from the gradient signal)
        len > 80% of max_len         -> linear penalty to -factor at max_len, floored at 0

    Without it, rambling/truncated samples keep partial credit, length drifts upward and
    mid-tier eval regresses.
    """
    soft_limit = int(0.8 * max_len)
    # Measuring truncation is not the same act as penalising it. Returning {} when the
    # penalty is off left `reward/frac_truncated` dead on every run that did not opt into
    # reward shaping — so "how much is being cut off?" could only be answered by changing
    # the objective. Count first, unconditionally; shape only if asked.
    n_trunc_only = sum(1 for sr in stop_reasons if sr == "length")
    if factor <= 0:
        return scores, {"reward/frac_truncated": n_trunc_only / max(1, len(scores)),
                        "reward/frac_softpenalty": 0.0}
    buf = max(max_len - soft_limit, 1)
    out, n_trunc, n_soft = [], 0, 0
    for s, ln, sr in zip(scores, resp_lens, stop_reasons, strict=True):
        if sr == "length":                       # hit max_tokens → truncated
            out.append(0.0)
            n_trunc += 1
            continue
        if ln > soft_limit:
            s = max(0.0, s - factor * (ln - soft_limit) / buf)
            n_soft += 1
        out.append(s)
    n = max(1, len(scores))
    return out, {"reward/frac_truncated": n_trunc / n, "reward/frac_softpenalty": n_soft / n}


def build_datums(prompts, sample_results, advantages, tok):
    """(prompt, sampled tokens, per-sample advantage) -> list[types.Datum].

    Layout is the cookbook's ``recipes/rl_loop.py`` verbatim: the datum's input is
    prompt + response[:-1], targets are shifted by one, and prompt positions get
    advantage 0.0 — which is what masks the prompt out of the policy-gradient loss
    (the service's RL losses take no separate `weights` mask).
    """
    # numpy: same CLIENT-side-of-the-wire rule as grpo_group_advantages. The SDK's
    # TensorData.from_numpy is wire-equivalent to from_torch for these dense 1-D arrays.
    import numpy as np

    from . import types
    from .types import TensorData

    datums, resp_txt, n_gen_tokens = [], [], 0
    k = 0
    for prompt, res in zip(prompts, sample_results, strict=True):
        for seq in res.sequences:
            adv = float(advantages[k])
            k += 1
            toks, lps = list(seq.tokens), list(seq.logprobs or [])
            resp_txt.append(tok.decode(toks, skip_special_tokens=True))
            n_gen_tokens += len(toks)
            if len(toks) < 2 or len(lps) != len(toks):
                continue                      # nothing to learn from / no rollout logprobs
            if adv == 0.0:
                continue                      # zero-advantage sample contributes no gradient
            ob_len = prompt.length - 1
            mi = prompt.append(types.EncodedTextChunk(tokens=toks[:-1]))
            target_tokens = [0] * ob_len + toks
            padded_logprobs = [0.0] * ob_len + lps
            padded_adv = [0.0] * ob_len + [adv] * (mi.length - ob_len)
            assert mi.length == len(target_tokens) == len(padded_logprobs) == len(padded_adv)
            datums.append(types.Datum(
                model_input=mi,
                loss_fn_inputs={
                    "target_tokens": TensorData.from_numpy(np.asarray(target_tokens, dtype=np.int64)),
                    "logprobs": TensorData.from_numpy(np.asarray(padded_logprobs, dtype=np.float32)),
                    "advantages": TensorData.from_numpy(np.asarray(padded_adv, dtype=np.float32)),
                },
            ))
    return datums, resp_txt, n_gen_tokens


def kl_shape_advantages(datums, ref_logprobs, coef, clip=10.0):
    """Client-side KL-to-reference, folded into the advantages. Returns kl:mean.

    The head has no KL stage (its loss allowlist refuses `kl_coef`), so the penalty rides
    the only per-token channel the wire has. Under the IS loss `-adv * ratio`, the gradient
    at ratio=1 w.r.t. logp is `-adv`; low_var_kl (k3 = e^(ref-lp) - (ref-lp) - 1) has
    gradient `1 - e^(ref-lp)`, so `adv -= coef * (1 - e^(ref-lp))` is gradient-identical to
    a `low_var_kl` KL loss term in the trainer — and one-step-off, like the
    ratio: `lp` is the rollout policy's logprob, the current one is not visible client-side.
    `ref_logprobs[i]` is the reference's per-position list for datum i's FULL sequence
    (prompt + response), None at position 0 — exactly what compute_logprobs returns.
    """
    import numpy as np

    from .types import TensorData

    if not coef or not datums:
        return 0.0
    kls, n_tok = 0.0, 0
    for d, ref_full in zip(datums, ref_logprobs, strict=True):
        adv = d.loss_fn_inputs["advantages"].to_numpy().astype(np.float64)
        lp = d.loss_fn_inputs["logprobs"].to_numpy().astype(np.float64)
        # target j (the token after input j) is the reference's position j+1
        ref = np.asarray([np.nan if v is None else v for v in ref_full[1:]], dtype=np.float64)
        if ref.shape != lp.shape:
            raise ValueError(f"reference returned {ref.shape[0]} logprobs for a datum of "
                             f"{lp.shape[0]} targets")
        m = (adv != 0.0) & np.isfinite(ref)               # response tokens with a reference
        diff = np.clip(ref[m] - lp[m], -clip, clip)
        kls += float(np.sum(np.exp(diff) - diff - 1.0))
        n_tok += int(m.sum())
        adv[m] -= float(coef) * (1.0 - np.exp(diff))
        d.loss_fn_inputs["advantages"] = TensorData.from_numpy(adv.astype(np.float32))
    return kls / max(1, n_tok)


def prescale_advantages(datums, token_level: bool) -> None:
    """Fold a loss aggregation mode (token-mean or seq-mean-token-mean) into the advantages, in place.

    The head's loss contract is SUM (coalesced grads must add), while the baselines trained
    on an aggregated (mean) loss. Both aggregations are linear in the advantage, so scaling each
    token's advantage is gradient-identical (also under GSPO's straight-through ratio) and
    invariant to the head's dp-padding (pad rows are mask-0 and never enter the counts):
      token_level=True  -> `token-mean`:           a /= total scored tokens in the batch
      token_level=False -> `seq-mean-token-mean`:  a /= (this datum's scored tokens * n scored datums)
    Skipping the scale for False was NOT seq-mean: it was a raw sum, ~batch-tokens× harder
    than the baselines for the same `lr` (grad_norm 6e4 on the Qwen GSPO recipe, every step clipped).
    numpy, not torch: the driver env has no torch by design (module docstring)."""
    import numpy as np

    from .types import TensorData

    advs = [d.loss_fn_inputs["advantages"].to_numpy() for d in datums]
    counts = [int(np.count_nonzero(a)) for a in advs]
    scored_datums = sum(1 for c in counts if c)
    if not scored_datums:
        return
    total = float(sum(counts))
    for d, a, c in zip(datums, advs, counts, strict=True):
        if not c:
            continue
        denom = total if token_level else float(c * scored_datums)
        d.loss_fn_inputs["advantages"] = TensorData.from_numpy(a / denom)


def _clip_band(loss_fn_config: dict) -> tuple[float, float] | None:
    """The ratio band the sent config clips to, or None when it sends no clip threshold."""
    if not CLIP_THRESHOLD_KEYS & loss_fn_config.keys():
        return None
    return (float(loss_fn_config.get("clip_low_threshold", PPO_DEFAULT_CLIP_LOW_THRESHOLD)),
            float(loss_fn_config.get("clip_high_threshold", PPO_DEFAULT_CLIP_HIGH_THRESHOLD)))


def _clip_binding_count(ratio, advantages, band: tuple[float, float]) -> int:
    """Positions where PPO's pessimistic min() takes the clipped branch: clip(r) * A < r * A."""
    import numpy as np
    return int(np.count_nonzero(np.clip(ratio, *band) * advantages < ratio * advantages))


def importance_ratio_stats(datums: list, loss_fn_outputs, loss_fn_config: dict) -> dict:
    """Trainer-vs-sampler log-ratio per datum, from the per-datum `logprobs` the head returns
    with every forward_backward. The loss is clamped at e^10 and PPO's min() leaves a blown-up
    ratio on a NEGATIVE advantage unclipped, so garbage ratios still print a finite loss. The
    sequence-mean log-ratio over the scored positions is what GSPO exponentiates; its max and
    the share of datums at/over the clamp are the numbers that say whether the head's forward
    and the sampler agree at all."""
    if not loss_fn_outputs or len(loss_fn_outputs) != len(datums):
        return {}
    import numpy as np
    def _np(t):
        return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t.data, dtype=np.float64)

    sequence_ratio = bool(loss_fn_config.get("sequence_ratio", 0))
    band = _clip_band(loss_fn_config)
    seq, expected, adv_abs = [], 0.0, []
    n_scored = []
    clip_binding = 0
    for d, out in zip(datums, loss_fn_outputs, strict=True):
        if "logprobs" not in out or not {"logprobs", "advantages"} <= d.loss_fn_inputs.keys():
            continue
        lp_train = _np(out["logprobs"])
        lp_samp = d.loss_fn_inputs["logprobs"].to_numpy().astype(np.float64)
        adv = d.loss_fn_inputs["advantages"].to_numpy().astype(np.float64)
        scored = adv != 0
        if lp_train.shape != lp_samp.shape or not scored.any():
            continue
        log_ratio = lp_train - lp_samp
        r = float(log_ratio[scored].mean())
        seq.append(r)
        n_scored.append(int(scored.sum()))
        # The head's loss:sum for this datum while no scored ratio leaves the clip band (unclipped, as sent).
        per_pos = np.minimum(r if sequence_ratio else log_ratio[scored], 10.0)
        ratio = np.broadcast_to(np.exp(per_pos), adv[scored].shape)
        expected += float(-(adv[scored] * ratio).sum())
        if band is not None:
            clip_binding += _clip_binding_count(ratio, adv[scored], band)
        adv_abs.append(np.abs(adv[scored]))
    if not seq:
        return {}
    a = np.asarray(seq)
    adv_abs = np.concatenate(adv_abs)
    # adv_abs:sum is an UNNORMALISED sum over scored tokens, so two arms whose responses
    # differ in length cannot be compared without the divisor.
    stats = {"is/seq_log_ratio:mean": float(a.mean()), "is/seq_log_ratio:max": float(a.max()),
             "is/seq_log_ratio:min": float(a.min()),
             "is/seq_log_ratio:frac_over_1": float((np.abs(a) > 1.0).mean()),
             "is/seq_log_ratio:frac_clamped": float((a >= 10.0).mean()),
             "is/loss_expected:sum": expected,
             "is/adv_abs:sum": float(adv_abs.sum()), "is/adv_abs:max": float(adv_abs.max()),
             "is/scored_tokens:sum": float(sum(n_scored)),
             "is/scored_tokens:mean": float(np.mean(n_scored)) if n_scored else 0.0,
             "is/adv_abs:per_token": float(adv_abs.sum() / max(1, sum(n_scored)))}
    if band is not None:
        # Scored positions only: the service's ppo_clipped_fraction also counts the advantage-0 prompt.
        stats["is/clip_fraction:mean"] = clip_binding / sum(n_scored)
    return stats
