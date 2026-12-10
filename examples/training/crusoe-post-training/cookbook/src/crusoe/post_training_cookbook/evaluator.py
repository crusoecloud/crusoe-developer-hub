"""Held-out pass@1 / pass@n / mean reward per eval split, on the sampler the loop trains."""
from __future__ import annotations

from .data import iter_rows
from .grpo import sampling_params
from .scoring import score_responses
from .scoring.ifeval import answer_text


class Evaluator:
    """pass@1 / pass@n / mean reward per eval split, byte-identical metric names to the
    other arms (val-aux/<split>/solved/mean@N ...) so all drivers overlay on one panel."""

    def __init__(self, cfg: dict, reward_fn=score_responses):
        self.cfg = cfg
        self.reward_fn = reward_fn
        lg = cfg.get("logging", {}) or {}
        self.splits = lg.get("eval_datasets", {}) or {}
        self.n = int(lg.get("n_samples_per_eval_prompt", 2))
        self.max_prompts = int(lg.get("eval_max_prompts", 64))
        # EVAL BUDGET, SEPARATE FROM THE TRAINING ONE — defaults to it, so nothing changes for a
        # recipe that does not set it. Measured on Qwen3.5-4B x apps/taco: at step 0,
        # on the IDENTICAL untrained policy, hard-split pass@1 is 0.078 under a 1024 cap and
        # 0.156 under 4096. It doubles. So a band measured at the training cap is measuring the
        # cap as much as the model, and raising the TRAINING cap to fix that costs 2.47x the
        # step time for no measured gain in learning (three arms, deltas inside the noise of
        # seven identical ones). Raising the EVAL cap alone fixes the number without touching
        # what the policy is trained under, which is the intervention the measurement points at.
        self.params = sampling_params(cfg, float(lg.get("eval_temperature", 0.5)),
                                      int(lg.get("eval_max_response_len")
                                          or cfg["rollout"]["max_response_len"]), [])

    def run(self, sampler, step: int) -> dict:
        tok = sampler.get_tokenizer()
        metrics: dict[str, float] = {}
        for name, jsonl in self.splits.items():
            try:
                rows = list(iter_rows(jsonl, shuffle=False, limit=self.max_prompts))
                prompts, gts = [], []
                for r in rows:
                    mi = sampler.render_prompt(r["input"])
                    if mi is not None:
                        prompts.append(mi)
                        gts.append(r.get("label", "{}"))
                # Same stops as the training rollout: an eval that let a base model run
                # on into an invented next turn would grade a different question.
                params = self.params
                fn = getattr(sampler, "stop_sequences", None)
                if callable(fn) and (stops := list(fn())):
                    params = sampling_params(
                        self.cfg, float((self.cfg.get("logging", {}) or {}).get(
                            "eval_temperature", 0.5)),
                        int((self.cfg.get("logging", {}) or {}).get("eval_max_response_len")
                            or self.cfg["rollout"]["max_response_len"]), stops)
                futs = sampler.sample_batch(prompts, self.n, params)
                res = [f.result() for f in futs]
                seqs = [s for r_ in res for s in r_.sequences]
                texts = [answer_text(tok, s.tokens) for s in seqs]
                # 'length' = hit max_tokens = truncated, the same predicate the training
                # path uses (grpo.shape_overlong), so eval and train agree on the word.
                trunc = [str(getattr(s, "stop_reason", "")) == "length" for s in seqs]
                lens = [len(s.tokens) for s in seqs]
                flat_gts = [g for g in gts for _ in range(self.n)]
                det = self.reward_fn(self.cfg, None, texts, flat_gts, detail=True)
                solved = [float(d["solved"]) for d in det]
                rew = [float(d["score"]) for d in det]
                groups = [solved[i:i + self.n] for i in range(0, len(solved), self.n)]
                p1 = sum(solved) / max(1, len(solved))
                pn = sum(max(g) for g in groups) / max(1, len(groups))
                metrics[f"val-aux/{name}/solved/mean@{self.n}"] = p1
                metrics[f"val-aux/{name}/solved/best@{self.n}"] = pn
                metrics[f"val-core/{name}/reward/mean@{self.n}"] = sum(rew) / max(1, len(rew))
                # Truncation, and the split that makes it interpretable. A bare fraction
                # cannot separate "cut off before finishing" from "wrong, and also long":
                # both score 0. Conditioning solved-rate on truncation does separate them —
                # if solved_if_complete is much higher, the cap is eating real solutions.
                n_t = sum(trunc)
                metrics[f"val-aux/{name}/frac_truncated"] = n_t / max(1, len(trunc))
                metrics[f"val-aux/{name}/resp_len_mean"] = sum(lens) / max(1, len(lens))
                metrics[f"val-aux/{name}/resp_len_max"] = float(max(lens, default=0))
                if 0 < n_t < len(trunc):
                    # strict=True, not because a mismatch is expected but because it is
                    # IMPOSSIBLE: `trunc` is one entry per sequence, and score_responses maps
                    # over zip(responses, ground_truths, strict=True) so `det` -- and therefore
                    # `solved` -- is one entry per sequence too. If they ever diverge, the
                    # averages below would be computed over a silently truncated pairing and
                    # this metric would under-report exactly what it exists to expose. The
                    # caller catches Exception and reports the eval as non-fatal, so a raise
                    # here is loud without costing the run.
                    metrics[f"val-aux/{name}/solved_if_truncated"] = (
                        sum(sv for sv, t in zip(solved, trunc, strict=True) if t) / n_t)
                    metrics[f"val-aux/{name}/solved_if_complete"] = (
                        sum(sv for sv, t in zip(solved, trunc, strict=True) if not t)
                        / (len(trunc) - n_t))
                print(f"[crusoe][eval step {step}] {name}: pass@1={p1:.3f} "
                      f"pass@{self.n}={pn:.3f} (n={len(solved)}) "
                      f"trunc={n_t / max(1, len(trunc)):.3f} "
                      f"len_mean={sum(lens) / max(1, len(lens)):.0f}")
            except Exception as e:  # noqa: BLE001 — eval must never kill training
                print(f"[crusoe][eval step {step}] {name} FAILED (non-fatal): "
                      f"{type(e).__name__}: {e}")
        return metrics
