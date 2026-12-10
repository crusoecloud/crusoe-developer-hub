"""Fully parallel, cluster-distributed reward execution for the crusoe.post_training loop.

Two independent wins over the inline ``score_responses`` call (measured at ~30 s/step
serial on a 560-sequence step):

  DISTRIBUTED  the sandbox scoring fans out as Ray tasks across ALL cluster CPUs
               (the gen pods' cores sit idle during generation — the head-node thread
               pool contended with the driver + agent-loop machinery instead).
  PRE-SCORED   ``prescore()`` starts scoring the moment the sample futures resolve —
               i.e. during the PREVIOUS step's train phase in the one-step-off loop —
               so the training loop's exposed wait is only the residual.

Degrades gracefully: with Ray unavailable (unit tests, laptop runs) it falls back to the
proven local thread-pool scorer (``score_responses`` in .batch).
"""
from __future__ import annotations

import concurrent.futures as _cf
import contextlib
import time

# The shard is .shard: ray imports remote functions by module reference on the worker;
# the package __init__ is LAZY (PEP 562) precisely so that import does not drag in the
# crusoe-post-training SDK, which only the head node has installed.
from .batch import reward_env
from .ifeval import answer_text
from .shard import score_shard as _score_shard

_ZEROFILL_WARNED = False


def _warn_once_zerofill():
    global _ZEROFILL_WARNED
    if not _ZEROFILL_WARNED:
        _ZEROFILL_WARNED = True
        print("[crusoe-reward] scoring deadline hit — stuck shard cancelled and its "
              "groups given reward 0 (counted in last_zerofilled)")


class DistributedReward:
    """Cluster-wide sandbox reward with pre-scoring.

    cfg["reward"] knobs (all optional):
        distributed:      true (default) — ray fan-out; false = local thread pool
        num_shards:       ray tasks per batch (default 16)
        cpus_per_shard:   ray num_cpus per task (default 8) — sizes the sandbox pool too
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        rw = cfg.get("reward", {}) or {}
        self.enabled = bool(rw.get("distributed", True))
        self.num_shards = int(rw.get("num_shards", 16))
        self.cpus_per_shard = int(rw.get("cpus_per_shard", 8))
        # per-shard sandbox limits: the reward module sizes its own pools from these envs
        # every recipe `reward.*` limit, as the env the scorer reads (scoring/batch.py)
        self.reward_env = reward_env(cfg)
        # SIZED FROM THE PIPELINE DEPTH, not a constant. The training loop keeps
        # `max_steps_off_policy` batches in flight and submits one more each iteration, so it
        # needs depth+1 prescore tasks alive. At the old fixed 2 a recipe asking for depth 2
        # would queue its third batch behind a busy worker and get NO extra overlap -- the knob
        # would read as "no effect" while never actually engaging, which is the failure mode
        # this codebase has produced three times in one day.
        # depth+1, floored at 1: the loop holds `depth` batches and submits one more before it
        # trains. At depth 0 (synchronous) there is still exactly one prescore in flight, so the
        # pool must not be empty -- max_workers=0 raises.
        _depth = max(0, int((cfg.get("async_config", {}) or {}).get("max_steps_off_policy", 1)))
        self._pool = _cf.ThreadPoolExecutor(max_workers=max(1, _depth + 1),
                                            thread_name_prefix="crusoe-reward")
        self._stream_pool = _cf.ThreadPoolExecutor(max_workers=8,
                                                   thread_name_prefix="crusoe-reward-stream")
        # a scoring shard that exceeds this deadline is cancelled and its items are given
        # reward 0 (counted in last_zerofilled) — a stuck sandbox must never
        # stall the training step.
        self.score_deadline = float(rw.get("score_deadline_sec", 120))
        self.stream_cpus = int(rw.get("stream_cpus_per_group", 2))
        # persistent scorer ACTOR pool: the scorer is imported once per actor for the whole
        # run — kills the per-step worker-respawn/re-import churn that made bg scoring
        # swing 35-67s (the residual reward variance in a head-to-head).
        self.use_actor_pool = bool(rw.get("use_actor_pool", True))
        self.pool_size = int(rw.get("pool_size", 192))
        self._remote = None            # lazily-built ray remote fns (need ray.init'd first)
        self._ray_state = None         # None = not probed; True/False = cached _ray_ok
        self._remote_group = None
        self._actors: list = []
        self._rr = 0                   # round-robin cursor over the pool
        self.last_bg_seconds = 0.0     # prescore wall: generation + scoring tail (background)
        self.last_gen_seconds = 0.0    # ...of which waiting for the last sample future to resolve
        self.last_zerofilled = 0       # groups given reward 0 because scoring did not finish

    # ── core: score a list of texts, distributed when possible ──────────────────
    def score(self, texts: list, gts: list) -> list:
        """Blocking score of (texts, gts) → list of detail dicts, order preserved."""
        assert len(texts) == len(gts)
        if not texts:
            return []
        t0 = time.perf_counter()
        out = self._score_ray(texts, gts) if self._ray_ok() else self._score_local(texts, gts)
        self.last_bg_seconds = time.perf_counter() - t0
        return out

    def _ray_ok(self) -> bool:
        """Is ray usable for fan-out — CONNECTING if a cluster is reachable and we are not in it.

        This used to be `ray.is_initialized()` alone, which made the whole feature dead code:
        `distributed` defaults to TRUE, nothing in the driver ever calls `ray.init()`, and the
        driver runs as a standalone process outside the trainer's cluster. So every run silently
        fell back to the local thread pool — including the runs the goldens were derived from.
        The fallback is legitimate; being unable to ever leave it was not.

        Connection is attempted ONCE and the outcome cached: a per-batch retry against an absent
        cluster costs seconds of scoring time on every step.
        """
        if not self.enabled:
            return False
        if self._ray_state is not None:
            return self._ray_state
        try:
            import ray
            if not ray.is_initialized():
                # address="auto" finds the node-local raylet; a driver on a pod that never ran
                # `ray start` has none, which is a legitimate no-cluster answer, not an error.
                ray.init(address="auto", ignore_reinit_error=True,
                         log_to_driver=False, configure_logging=False)
            self._ray_state = ray.is_initialized()
        except Exception as exc:  # noqa: BLE001
            print(f"[reward] ray fan-out unavailable ({type(exc).__name__}: {exc}); "
                  f"scoring on the local thread pool")
            self._ray_state = False
        return self._ray_state

    def _score_ray(self, texts: list, gts: list) -> list:
        import ray

        # keyed by cpus_per_shard: a module global would bake in whichever
        # DistributedReward was constructed first and silently ignore later sizing.
        if self._remote is None:
            self._remote = ray.remote(num_cpus=self.cpus_per_shard)(_score_shard)
        n = len(texts)
        shards = min(self.num_shards, n)
        # contiguous chunks preserve order on gather
        bounds = [round(i * n / shards) for i in range(shards + 1)]
        refs = [self._remote.remote(self.reward_env, texts[a:b], gts[a:b])
                for a, b in zip(bounds, bounds[1:], strict=False) if b > a]
        out: list = []
        for part in ray.get(refs):
            out.extend(part)
        return out

    def _score_local(self, texts: list, gts: list) -> list:
        from .batch import score_responses
        return score_responses(self.cfg, None, texts, gts, detail=True)

    # ── pre-scoring: STREAMING — every trajectory goes straight to reward ────────
    def prescore(self, sample_futs: list, flat_gts: list, tokenizer) -> _cf.Future:
        """Background: as EACH sample future resolves, its trajectories are decoded and
        submitted to scoring immediately (per-group ray task / local thread) — no waiting
        for the rest of the batch. Gather applies the scoring deadline: a stuck shard is
        cancelled and its groups given reward 0 (last_zerofilled). Returns a Future of
        (results, seqs, texts, score_details), order preserved."""
        n_f = len(sample_futs)
        per = len(flat_gts) // max(1, n_f)          # group size (samples per prompt)

        def _task():
            t0 = time.perf_counter()
            use_ray = self._ray_ok()
            pos = {id(f): i for i, f in enumerate(sample_futs)}
            results: list = [None] * n_f
            texts_by, handles = [None] * n_f, [None] * n_f
            for f in _cf.as_completed(sample_futs):
                i = pos[id(f)]
                res = f.result()
                results[i] = res
                texts_i = [answer_text(tokenizer, s.tokens) for s in res.sequences]
                texts_by[i] = texts_i
                gts_i = flat_gts[i * per: (i + 1) * per]
                handles[i] = self._submit_group(texts_i, gts_i, use_ray)
            # PER-BATCH TIMINGS, RETURNED WITH THE BATCH -- not stashed on self.
            #
            # These used to be `self.last_gen_seconds` / `self.last_bg_seconds`: one shared
            # object, written HERE by a background thread and read by the training loop at log
            # time. The loop logs step N while THIS task belongs to batch N+1, so the value
            # recorded against a step was whatever a background thread had last written. In a
            # 41-step run that produced identical gen/bg on consecutive step pairs (0/1, 2/3,
            # 7/8, 11/12) and a reward_wait that alternated with 0.0 -- every phase mean in the
            # suite was computed over duplicated samples. `warm_from: 2` exists in the cases
            # because of the symptom; this is the cause.
            t_gen = time.perf_counter() - t0                  # waiting for the last sample
            det, zerofilled = self._gather(handles, per, use_ray)
            t_score = time.perf_counter() - t0 - t_gen        # decode + sandbox, DISJOINT
            # Back-compat: the eval path and any external reader still see the old attributes.
            # They carry the same race they always did and should not be used for new metrics.
            self.last_gen_seconds, self.last_bg_seconds = t_gen, t_gen + t_score
            self.last_zerofilled = zerofilled
            seqs = [s for r in results for s in r.sequences]
            texts = [t for ts in texts_by for t in ts]
            # PHASES THAT SUM. gen_wait and score are disjoint, so with train_sync, kl_ref and
            # reward_wait the step's accounting closes -- which is what makes a phase budget
            # readable. The old `gen` was NESTED inside `reward_bg` (gen + decode + score) and
            # nothing forced the total to reconcile, so a 10-19 s/step kl_ref went unnoticed
            # in every comparison.
            timings = {"gen_wait": t_gen, "score": t_score, "zerofilled": zerofilled}
            return results, seqs, texts, det, timings

        return self._pool.submit(_task)

    def _submit_group(self, texts: list, gts: list, use_ray: bool):
        """One prompt-group's trajectories → scoring, immediately.

        PER-SEQUENCE granularity on ray: a group task scoring its n sequences serially
        multiplies the worst case (n seqs x tests x 3s timeouts — measured 131s bg
        spikes); one 1-CPU task per sequence makes the batch's scoring time ~= the
        slowest single sequence, and the cluster has cores for all of them at once."""
        if use_ray:
            import ray
            if self.use_actor_pool:
                pool = self._ensure_actors()
                pairs = []
                for t, g in zip(texts, gts, strict=True):
                    i = self._rr % len(pool)
                    self._rr += 1
                    pairs.append((pool[i].score.remote([t], [g]), i))
                return ("ray_pool", pairs)
            if self._remote_group is None:
                self._remote_group = ray.remote(num_cpus=1)(_score_shard)
            env = dict(self.reward_env)
            refs = [self._remote_group.remote(env, [t], [g]) for t, g in zip(texts, gts, strict=True)]
            return ("ray_multi", refs)
        return ("local", self._stream_pool.submit(_score_shard, self.reward_env, texts, gts))

    def _make_actor(self):
        import ray

        from .shard import ScorerActorImpl
        env = dict(self.reward_env)
        cls = ray.remote(num_cpus=1)(ScorerActorImpl)
        if hasattr(cls, "options"):
            cls = cls.options(scheduling_strategy="SPREAD")
        return cls.remote(env)

    def _ensure_actors(self) -> list:
        if not self._actors:
            self._actors = [self._make_actor() for _ in range(self.pool_size)]
            print(f"[crusoe-reward] scorer actor pool up: {self.pool_size} x 1 CPU (SPREAD)")
        return self._actors

    def _gather(self, handles: list, per: int, use_ray: bool) -> tuple[list, int]:
        """Ordered gather with the scoring deadline.

        NOTE ON THE NAME. This counts GROUPS WHOSE REWARD WAS NOT COMPUTED and was set to 0 —
        a sandbox that hung, an actor that died, a shard that blew the deadline. It has nothing
        to do with the generation tail: it runs entirely after the last sample has arrived. A
        nonzero value means the reward signal is WRONG for those groups, not that the step was
        slow, which is why it is reported as health and never as timing.
        """
        deadline = time.monotonic() + self.score_deadline
        zeros = lambda: [{"score": 0.0, "solved": 0.0, "zerofilled": 1.0}  # noqa: E731
                         for _ in range(per)]
        out: list = []
        zerofilled = 0
        one_zero = lambda: {"score": 0.0, "solved": 0.0, "zerofilled": 1.0}  # noqa: E731
        for kind, h in handles:
            left = max(0.0, deadline - time.monotonic())
            try:
                if kind == "ray_pool":                       # (ref, actor_idx) pairs
                    import ray
                    got = []
                    for ref, ai in h:
                        left = max(0.0, deadline - time.monotonic())
                        ready, _ = ray.wait([ref], timeout=left)
                        if not ready:
                            zerofilled += 1
                            got.append(one_zero())
                            # a truly hung actor poisons every future round-robin hit —
                            # kill and replace its pool slot (cancel cannot preempt a
                            # running sync actor task)
                            with contextlib.suppress(Exception):
                                ray.kill(self._actors[ai])
                            self._actors[ai] = self._make_actor()
                            _warn_once_zerofill()
                        else:
                            got.extend(ray.get(ref))
                    out.extend(got)
                elif kind == "ray_multi":                    # per-sequence refs
                    import ray
                    got = []
                    for ref in h:
                        left = max(0.0, deadline - time.monotonic())
                        ready, _ = ray.wait([ref], timeout=left)
                        if not ready:
                            zerofilled += 1
                            with contextlib.suppress(Exception):
                                ray.cancel(ref, force=True)
                            got.append(one_zero())
                            _warn_once_zerofill()
                        else:
                            got.extend(ray.get(ref))
                    out.extend(got)
                else:                                        # "local" thread-pool future
                    out.extend(h.result(timeout=left))
            except Exception as e:  # noqa: BLE001
                # NOT just TimeoutError: a RayTaskError (actor OOM, worker death, a bug in
                # score_shard) would otherwise propagate out of prescore() and kill the
                # training loop at pre.result(). Reward is best-effort like eval — zero-fill
                # the group, count it, keep training.
                zerofilled += 1
                if not isinstance(e, (TimeoutError, _cf.TimeoutError)):
                    print(f"[crusoe-reward] group FAILED ({type(e).__name__}: {e}) — "
                          "zero-filled, training continues")
                out.extend(zeros())
                _warn_once_zerofill()
        return out, zerofilled

    # Evaluator-compatible reward_fn signature
    def as_reward_fn(self):
        """Evaluator-compatible scorer that does NOT poison training telemetry: eval's
        blocking score() used to overwrite last_bg_seconds, so the step after every eval
        reported a meaningless reward_bg (observed 0.8s for 560 sequences). The stat is
        saved and restored around the eval call."""
        def _fn(cfg, _prompts, texts, gts, detail=False):
            saved = self.last_bg_seconds
            try:
                det = self.score(list(texts), list(gts))
            finally:
                self.last_eval_seconds = self.last_bg_seconds   # its own namespace
                self.last_bg_seconds = saved
            return det if detail else [d.get("score", 0.0) for d in det]
        return _fn
