#!/usr/bin/env python3
"""The short GRPO driver on the crusoe.post_training package — the whole loop, ~100 lines.

Everything mechanical lives in the objects (client.py) and the recipe layer;
this file is only the experiment: data in, reward, advantage, one-step-off topology,
logging. Run from anywhere the crusoe.post_training_cookbook package is importable:

    python -m crusoe.post_training_cookbook.training --list-recipes
    python -m crusoe.post_training_cookbook.training --config qwen3.8-27b_ifbench_e01
    python -m crusoe.post_training_cookbook.training --config ./my-copy.yaml --mode debug_minimal --steps 4

TWO MECHANISMS, CHOSEN BY THE RECIPE. A recipe with a `multi_turn:` section (guess_number,
TicTacToe) is an environment task: the model acts, the environment answers, repeat. This loop is
single-turn and cannot step an environment, so those recipes are handed to the
upstream environment trainer instead, with `crusoe.post_training.ServiceClient` in place of the
stock client (see `multi_turn.py`). Every other recipe runs the single-turn loop below.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as _cf
import json
import os
import time

from . import multi_turn, phases
from .checkpoints import (
    Checkpointer,
    CountedBatches,
    FinalSave,
    ResumeRefusedError,
    RunSchedule,
    SavePoint,
    SavePointLog,
    load_training_state,
    resume_point,
)
from .client import ServiceClient
from .config import (
    SERVICE_SECTION,
    load_config,
    pipeline_depth,
    service_override_path,
    validate_recipe,
)
from .data import batches
from .evaluator import Evaluator
from .grpo import (
    Schedules,
    grpo_group_advantages,
    head_objective,
    kl_shape_advantages,
    prescale_advantages,
    require_honored_grpo,
    shape_overlong,
)
from .refill import GroupPool, RefillPolicy, ScoredPool, refill_live_groups, select_live_first
from .scoring.distributed import DistributedReward
from .tracking import Tracking, resolve_backends


def _dump_responses(cfg: dict, step: int, det: list, seqs: list, texts: list,
                    scores: list, adv: list, valid: list) -> None:
    """Auditable rewards: responses + per-sample grading, one gzip jsonl per step.

    Without this, response texts were discarded after scoring, and a grading hole was
    undetectable precisely because nothing could be
    re-scored: train and eval shared the grader, so an exploit inflated both and they
    could not cross-check. ~0.5 MB/step gzipped at the shipped batch size. Off switch:
    logging.dump_responses: false.
    """
    if not (cfg.get("logging", {}) or {}).get("dump_responses", True):
        return
    import gzip
    import os
    d = os.path.join(cfg["paths"]["output_dir"], "responses")
    os.makedirs(d, exist_ok=True)
    with gzip.open(os.path.join(d, f"step_{step:05d}.jsonl.gz"), "wt") as f:
        for i, s_ in enumerate(seqs):
            f.write(json.dumps({
                "step": step, "i": i,
                "tokens": len(s_.tokens), "stop": str(getattr(s_, "stop_reason", "")),
                "score": float(scores[i]) if i < len(scores) else None,
                "advantage": float(adv[i]) if i < len(adv) else None,
                "zerofilled": int(not valid[i]) if i < len(valid) else 0,
                "detail": {k: v for k, v in (det[i] or {}).items()
                           if isinstance(v, (int, float, str))} if i < len(det) else {},
                "text": texts[i] if i < len(texts) else None,
            }, ensure_ascii=False) + "\n")


def _apply_overrides(cfg: dict, overrides: list[str]) -> None:
    """Apply `--set dotted.key=value` in place.

    Exists for the container case: the recipe YAMLs are baked into the image, so the
    paths they name (model and /tmp/*.jsonl data paths) have to be redirectable from the
    command line. Deliberately strict — an unknown key is a typo, and silently creating
    it would mean the run ignores your override and looks fine doing it.
    """
    import yaml
    # A key absent from every recipe cannot be patched, because --set refuses what does not
    # exist — which is the right default (a typo fails loudly) and wrong for a knob whose whole
    # purpose is to be injected per run. Such cases:
    #   service.*                     what a remote-backend run must supply from the CLI
    #   logging.eval_max_response_len an EVAL budget distinct from the training one. It defaults
    #                                 to rollout.max_response_len, so no recipe declares it —
    #                                 and it shipped unreachable from --set for exactly that
    #                                 reason, which made the intervention it exists for
    #                                 impossible to perform.
    #   logging.wandb_project         per user, so recipes leave it out (W&B is off without it)
    # Sections a --set may CREATE, with the keys each may create. Everything else must already
    # exist in the recipe, so a typo is refused rather than silently adding a key nobody reads.
    _CREATABLE = {SERVICE_SECTION: {"backend", "base_url", "api_key_env", "base_model", "rank"},
                  "logging": {"eval_max_response_len", "wandb_project"},
                  # Rollout pipeline depth. Absent from every shipped recipe because the default
                  # (1) is the historical one-step-off behaviour, so a run that wants to vary it
                  # has nothing to override -- it has to create the section.
                  "async_config": {"max_steps_off_policy"},
                  # On by default (export_final_sampler, save_final), so absent from every recipe.
                  "training": {"export_final_sampler", "save_final"}}
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"--set expects DOTTED.KEY=VALUE, got {item!r}")
        key, _, raw = item.partition("=")
        parts = service_override_path([p for p in key.strip().split(".") if p])
        if not parts:
            raise SystemExit(f"--set expects DOTTED.KEY=VALUE, got {item!r}")
        node = cfg
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                if p in _CREATABLE:
                    node[p] = {}
                else:
                    raise SystemExit(f"--set {key}: {p!r} is not a config section")
            node = node[p]
        leaf = parts[-1]
        if leaf not in node:
            allowed = _CREATABLE.get(parts[0]) if len(parts) == 2 else None
            if not (allowed and leaf in allowed):
                raise SystemExit(
                    f"--set {key}: no such key in the config. Overrides patch existing "
                    "keys only, so a typo fails here rather than being silently ignored.")
        node[leaf] = yaml.safe_load(raw)


#: Where the crusoe lane's shipped recipes live. ONE copy of this path: a second copy, in a
#: per-recipe launcher module, is what silently broke when `configs/` became
#: `client_configs/crusoe/` -- the launcher raised on a recipe sitting right there in the wheel.
RECIPE_PACKAGE = "crusoe.post_training_cookbook.client_configs.crusoe"


def shipped_recipes() -> list[str]:
    """Every recipe packaged in this wheel, by the name `--config` accepts."""
    from importlib.resources import files
    return sorted(p.name[:-len(".yaml")]
                  for p in files(RECIPE_PACKAGE).iterdir() if p.name.endswith(".yaml"))


def resolve_config(config: str) -> str:
    """`--config` takes a shipped recipe's NAME or a path to a yaml file.

    A path wins, so an edited copy always runs in preference to the wheel's. A name resolves
    against the packaged recipes with or without the `.yaml`, which is the only way to name
    one once the package is pip-installed and the recipes are inside site-packages with no
    path a person can type.
    """
    from importlib.resources import files

    if os.path.isfile(config):
        return config
    stem = config[:-len(".yaml")] if config.endswith(".yaml") else config
    path = files(RECIPE_PACKAGE).joinpath(f"{stem}.yaml")
    if not path.is_file():
        raise SystemExit(f"no file at {config!r}, and no shipped recipe by that name.\n"
                         "shipped recipes:\n  " + "\n  ".join(shipped_recipes()))
    return str(path)




def _stops(sampler) -> list[str]:
    """The sampler's renderer stop strings, or none if this client does not expose them."""
    fn = getattr(sampler, "stop_sequences", None)
    return list(fn()) if callable(fn) else []


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="a shipped recipe's name (see --list-recipes) or a path "
                                     "to a yaml file; a real path always wins")
    ap.add_argument("--list-recipes", action="store_true",
                    help="print the recipes this wheel ships, and exit")
    ap.add_argument("--mode", default="normal", choices=["normal", "debug_minimal"])
    ap.add_argument("--steps", type=int, default=None, help="override rollout.num_rollout")
    ap.add_argument("--resume-from", default=None, metavar="CKPT_PATH",
                    help="load a training state before the loop, its adapter weights and its "
                         "optimizer state: the mill://<session>/weights/... path a '[crusoe] saved' "
                         "line printed. Weights only, with a warning, when the installed SDK "
                         "or the checkpoint cannot restore the optimizer state.")
    ap.add_argument("--start-step", type=int, default=None,
                    help="first step index of this process. Defaults to the updates a step-NNNNNN "
                         "checkpoint holds (NN), else 0; a resume from any other name needs it. The "
                         "lr schedule, data order, eval and save numbering all continue from there.")
    ap.add_argument("--no-wandb", action="store_true",
                    help="drop wandb from the resolved backends (other backends still run)")
    ap.add_argument("--logger", default=None,
                    help="comma-separated logging backends, overriding logging.backend in the "
                         "YAML: wandb,mlflow,tensorboard,console,file")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="DOTTED.KEY=VALUE",
                    help="override one config key, repeatable: "
                         "--set paths.data=/data/train.jsonl --set lora.rank=64. The value "
                         "is parsed as YAML, so 8, 1e-5, true and null keep their types.")
    args = ap.parse_args(argv)
    if args.list_recipes:
        print("\n".join(shipped_recipes()))
        return
    if not args.config:
        ap.error("--config is required (a shipped recipe's name or a path); "
                 "--list-recipes shows the names")

    cfg = load_config(resolve_config(args.config), args.mode)
    if args.steps:
        cfg.setdefault("rollout", {})["num_rollout"] = int(args.steps)
    if multi_turn.is_multi_turn(cfg):
        used = [f"--{f.replace('_', '-')}" for f in multi_turn.SINGLE_TURN_ONLY_FLAGS
                if getattr(args, f)]
        if used:
            ap.error(f"{used} apply to the single-turn loop only")
        if args.logger and set(args.logger.split(",")) - {"wandb", "console"}:
            ap.error("the multi-turn path logs to wandb and its log_path only")
        _apply_overrides(cfg, args.overrides)
        if args.no_wandb:                       # after --set, so a --set project cannot undo it
            cfg.setdefault("logging", {})["wandb_project"] = None
        return multi_turn.run(validate_recipe(cfg))
    # Overrides first, then the one validation: a `--set` value is refused exactly as the same
    # value written into the recipe would be.
    _apply_overrides(cfg, args.overrides)
    cfg = validate_recipe(cfg)
    ro, g, tr, lg = cfg["rollout"], cfg["grpo"], cfg["training"], cfg.get("logging", {})
    require_honored_grpo(g)   # a key the wire cannot carry is refused here, not ignored
    n, bs = int(ro["n_samples_per_prompt"]), int(ro["batch_size"])
    bs_gen = max(bs, int(round(bs * float(g.get("oversample_factor", 1.0))))) \
        if g.get("dynamic_sampling") else bs
    out_dir = cfg["paths"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    # Resolved before a session opens, so a resume that cannot say where it starts costs nothing.
    save_log = SavePointLog(out_dir)
    try:
        resume = resume_point(args.start_step, args.resume_from, save_log)
    except ResumeRefusedError as error:
        ap.error(str(error))
    start_step = resume.start_step
    if start_step >= int(ro["num_rollout"]):
        ap.error(f"{args.resume_from} already holds {start_step} updates and rollout.num_rollout is "
                 f"{ro['num_rollout']}: nothing is left to train. Raise --steps to train past it.")
    if g.get("dynamic_sampling_refill") and resume.unrecorded_because:
        print(f"[crusoe] WARNING: {out_dir}: {resume.unrecorded_because}, and the refill draws a varying "
              "number of batches per step: skipping one batch per step, so the data order is not the "
              "uninterrupted run's", flush=True)

    # backend-agnostic logging: wandb / mlflow / tensorboard / console / file, resolved from
    # --logger > logging.backend > (wandb if wandb_project set). Metric key names are stable
    # across runs on purpose, and Tracking applies one fixed MLflow key sanitization so
    # `pass@k` metrics land on the same rewritten keys and still overlay.
    logger = Tracking(
        project_name=lg.get("wandb_project") or "crusoe-post-training",
        experiment_name=cfg["paths"]["model_name"] + "-crusoe",
        default_backend=resolve_backends(cfg, cli=args.logger, no_wandb=args.no_wandb),
        config=cfg,
        group=lg.get("group") or "crusoe-post-training-grpo",
        output_dir=out_dir,
    )

    print("[crusoe] engines are service-side; rewards score in a local pool")
    waiting_since = time.perf_counter()
    # A resume trains the checkpoint's adapter: its rank and switches, not the recipe's.
    sc = ServiceClient(config=cfg, checkpoint=args.resume_from)
    try:
        tc = sc.create_training_client()
        # our service refuses base-model sampling (sampling always names a
        # save_weights_for_sampler path). The fresh zero-init adapter IS the base
        # policy, so exporting it first is semantically identical — and exercises
        # export + adapter hot-load before step 0 instead of failing at step 0.
        sampler = tc.sync_and_get_sampler("000000-init")
        # A managed service provisions the session inside these three calls; the regression harness
        # subtracts this line from a run's wall clock, so a slow provision is not read as a slow run.
        print(f"[crusoe] service ready after {time.perf_counter() - waiting_since:.1f}s", flush=True)
        # fully parallel reward: ray fan-out across all cluster CPUs + pre-scoring that runs
        # inside the next batch's generation window (the head-to-head's ~30s serial reward
        # was the entire step-time deficit vs the in-process baseline)
        rewards = DistributedReward(cfg)
        sched, ev = Schedules(cfg), Evaluator(cfg, reward_fn=rewards.as_reward_fn())
        tok = sampler.get_tokenizer()
        # data.difficulty_weights re-shapes the mix by rejection (see data.iter_rows).
        # Unset => uniform.
        # data.seed picks the shuffle order (default 0), so repeated runs of one recipe can differ by data.
        # A resume skips the batches its checkpoint trained on, refill rounds included, so it sees what an
        # uninterrupted run would.
        data = CountedBatches(
            batches(cfg["paths"]["data"], bs_gen,
                    bool((cfg.get("data", {}) or {}).get("shuffle", True)),
                    seed=int((cfg.get("data", {}) or {}).get("seed", 0)),
                    difficulty_weights=(cfg.get("data", {}) or {}).get("difficulty_weights")),
            resume.data_position)
        # ROLLOUT PIPELINE DEPTH. `max_steps_off_policy` batches are in flight at once; the loop
        # trains B_{t-depth} while B_{t-depth+1}..B_t generate. Default 1 == the one-step-off
        # behaviour this file has always had, so nothing changes unless a recipe asks.
        #
        # WHY IT IS A KNOB. Measured on qwen3.5-4b (g4r3b, sampler decode telemetry, n=760):
        # aggregate generation throughput rises monotonically with concurrency -- 807 tok/s at
        # <16 sequences, 8,088 at 32-64, 16,292 at 128-192 -- and 44.2% of decode steps run below 64
        # concurrent, because a batch's longest sequences decode alone while the KV cache sits at 1%.
        # Overlapping batches is the only way to put sequences in that cache without changing the
        # GRPO batch shape.
        #
        # IT IS NOT FREE: depth N trains on a policy N steps stale. That is a modelling choice, not
        # just throughput, which is why it is named for the thing it costs.
        # 0 IS A LEGAL AND MEANINGFUL VALUE: fully SYNCHRONOUS, on-policy training. The batch is
        # submitted, waited for, and trained on within one iteration, so the policy that generated
        # the data is the policy being updated -- no staleness at all. It is the slowest setting and
        # the only one whose gradient is exactly on-policy, which makes it the reference an async
        # depth has to justify itself against.
        #
        # This used to be clamped with max(1, ...), so `max_steps_off_policy: 0` silently became 1
        # and a run asking for synchronous training got one-step-off instead -- and reported nothing
        # about the substitution. Sync was unreachable from any config.
        _depth = pipeline_depth(cfg)
        print(f"[crusoe] pipeline depth {_depth} — "
              + ("SYNCHRONOUS (on-policy: generate, wait, train)" if _depth == 0
                 else f"async, training on a policy up to {_depth} step(s) stale"))
        pending: collections.deque = collections.deque()      # (pre, prompts, gts, step), oldest first
        # grpo.dynamic_sampling_refill (opt-in): resample until bs live groups, as miles does; validate_recipe
        # requires the synchronous loop it needs.
        refill_on = bool(g.get("dynamic_sampling_refill"))
        # grpo.kl_loss_coef > 0 turns on client-side KL to the base policy (a low_var_kl
        # KL loss). The reference is the sampler as first created: base weights.
        kl_coef = float(g.get("kl_loss_coef", 0.0) or 0.0)
        if kl_coef and str(g.get("kl_loss_type", "low_var_kl")) != "low_var_kl":
            raise ValueError("grpo.kl_loss_type: only low_var_kl is implemented client-side")
        ref_sampler = sampler

        checkpointer = Checkpointer(tc, save_log)
        schedule = RunSchedule(int(ro["num_rollout"]), int(lg.get("eval_interval") or 0),
                               int(tr.get("save_interval") or 0))

        def _save_point(updates: int) -> SavePoint:
            # In-flight batches are drawn but not yet trained, so a resume draws them again.
            return SavePoint(updates, data.drawn - len(pending))

        if args.resume_from:
            # The adapter weights and the optimizer state into the actor ranks, as upstream resumes
            # (the weights alone where that cannot be), then push the loaded adapter to the engines BEFORE
            # the first generation — otherwise batch <start_step> is sampled by the base policy and trained
            # as if it came from the loaded one.
            print(f"[crusoe] resume: loading {args.resume_from}")
            restored = load_training_state(tc, args.resume_from)
            print(f"[crusoe] resume: loaded {'weights and optimizer state' if restored else 'weights only'}")
            sampler = tc.sync_and_get_sampler(start_step)
            print(f"[crusoe] resume: engines synced; continuing at step {start_step}")
        # Evals follow upstream: before training batch i, on the policy holding i updates.
        # This is batch <start_step>'s: the base policy at 0, a resumed policy when its count is due.
        if schedule.evaluates_after(start_step):
            evm = ev.run(sampler, start_step)
            if logger and evm:
                logger.log(evm, step=start_step)

        # EAGER KL-TO-REFERENCE. Everything a batch needs before its optimizer step that depends
        # only on the batch itself -- its scores, the dynamic-sampling selection, its advantages,
        # its datums -- and the reference-logprob requests for those datums are issued the moment
        # the batch's rollout and scoring resolve, on this pool, instead of when the loop reaches
        # its _train. The loop submits batch t's rollout BEFORE it trains batch t-1, so the old
        # order put t-1's KL (one compute_logprobs per datum) behind t's rollout requests, which
        # hold the service's sampler lane for the whole generation. The reference sampler is the
        # frozen zero-init export and nothing here reads training state, so the datums and the KL
        # values are exactly the ones the old order produced; only WHEN the requests leave moves.
        # Batch-granular on purpose: per-group issue would have to predict which groups dynamic
        # sampling keeps (live-first, index order, up to bs), which is only known once the batch
        # is scored.
        _prep_pool = _cf.ThreadPoolExecutor(max_workers=max(1, _depth) + 1,
                                            thread_name_prefix="crusoe-prep")

        def _render(rows):
            prompts, gts = [], []
            for r in rows:
                mi = sampler.render_prompt(r["input"])
                if mi is not None:
                    prompts.append(mi)
                    gts.append(r.get("label", "{}"))
            return prompts, gts

        def _draw_round(s0):
            """One more round of fresh prompt groups, sampled and scored now (the refill)."""
            prompts, gts = _render(next(data))
            futs = sampler.sample_batch(prompts, n, sched.sampling(s0, _stops(sampler)))
            res, seqs, texts, det, _ = rewards.prescore(
                futs, [x for x in gts for _ in range(n)], tok).result()
            return GroupPool(prompts, res, seqs, texts, det, n)

        def _shaped(det, seqs):
            """(shaped scores, valid mask, shaping metrics) of per-sample score details."""
            valid = [0.0 if d.get("zerofilled") else 1.0 for d in det]
            scores, shape_m = shape_overlong(
                [d.get("score", 0.0) for d in det], [len(s.tokens) for s in seqs],
                [s.stop_reason for s in seqs],
                int(ro["max_response_len"]),
                float((cfg.get("reward", {}) or {}).get("overlong_penalty_factor", 0.0)))
            return scores, valid, shape_m

        refill_policy = RefillPolicy(batch_size=bs, score=lambda pool: _shaped(pool.det, pool.seqs)[:2])

        def _prepare(pre, prompts, s0):
            """Background: wait for batch s0's rollout+scoring, select, build datums, issue KL."""
            res, seqs, texts, det, bt = pre.result()           # bt: THIS batch's own timings
            refill = None
            if refill_on:
                refill = refill_live_groups(GroupPool(prompts, res, seqs, texts, det, n),
                                            lambda: _draw_round(s0),
                                            refill_policy)
                prompts, res, seqs, texts, det = (refill.pool.prompts, refill.pool.res, refill.pool.seqs,
                                                  refill.pool.texts, refill.pool.det)
                print(f"[crusoe] step {s0}: refill ran {refill.rounds} extra round(s) of {bs_gen} groups; "
                      + ("filled" if refill.filled else "cap reached, padding with dead groups"))
            # A zero-filled (timed-out) group is unknown, not wrong: valid=0 keeps it out of mean, std,
            # liveness.
            scores, valid, shape_m = _shaped(det, seqs)

            if refill is not None:
                shape_m = {**shape_m, "refill_rounds": refill.rounds, "refill_filled": float(refill.filled)}
            if g.get("dynamic_sampling"):                      # keep bs live-first groups
                pool = GroupPool(prompts, res, seqs, texts, det, n)
                selection = select_live_first(ScoredPool(pool, scores, valid), bs)
                kept = selection.kept
                prompts, res, seqs, texts, det = (kept.pool.prompts, kept.pool.res, kept.pool.seqs,
                                                  kept.pool.texts, kept.pool.det)
                scores, valid = kept.scores, kept.valid
                # at probe step 2 a batch once ran 21% under target with no trace — say it
                if selection.live_count < bs:
                    print(f"[crusoe] step {s0}: only {selection.live_count}/{bs} live groups "
                          f"(dead groups padded in; their advantages are 0)")

            adv = grpo_group_advantages(scores, n, bool(g.get("rewards_normalization", False)),
                                        bool(g.get("normalize_advantages", False)),
                                        valid=valid).tolist()
            datums, resp_texts, gen_tokens = tc.build_datums(prompts, res, adv)
            kl_futs = None
            if kl_coef and datums:
                # KL-to-reference: the base policy (the zero-init export) scores every datum's
                # full sequence; grpo.kl_shape_advantages says why it is an advantage shift.
                from . import types
                kl_futs = [ref_sampler.compute_logprobs(d.model_input.append(types.EncodedTextChunk(
                            tokens=[int(d.loss_fn_inputs["target_tokens"].to_numpy()[-1])])))
                           for d in datums]
            return (res, seqs, texts, det, bt, scores, valid, shape_m, adv,
                    datums, resp_texts, gen_tokens, kl_futs)

        def _train(prep, prompts, gts, s0, t0, is_drain=False):
            """Train batch s0 from its prepared datums, then export the adapter to the sampler.
            Called once per generated batch — including the last one, after the loop."""
            nonlocal sampler

            t0_r = time.perf_counter()
            (res, seqs, texts, det, bt, scores, valid, shape_m, adv,
             datums, resp_texts, gen_tokens, kl_futs) = prep.result()
            reward_wait = time.perf_counter() - t0_r
            _dump_responses(cfg, s0, det, seqs, texts, scores, adv, valid)
            kl_mean = None
            if kl_futs is not None:
                # step_kl_ref is the FOREGROUND wait for the reference logprobs: the requests left
                # when this batch finished scoring, so whatever already landed costs nothing here.
                t0_k = time.perf_counter()
                kl_mean = kl_shape_advantages(datums, [f.result() for f in kl_futs], kl_coef)
                kl_s = time.perf_counter() - t0_k
            if not datums:
                print(f"[crusoe] WARNING step {s0}: ZERO datums — nothing was trained this "
                      "step (all advantages zero/masked, or every response truncated). A run "
                      "that prints this every step is not training.")
            if datums:
                # the loss aggregation mode, folded into the advantages (grpo.prescale_advantages
                # says why): token_level_loss true = token-mean, false = seq-mean-token-mean.
                prescale_advantages(datums, bool(g.get("token_level_loss", True)))
            t0_t = time.perf_counter()
            loss_fn, loss_fn_config = head_objective(g)
            metrics = (tc.train_step(datums, lr=sched.lr(s0), loss_fn=loss_fn, loss_fn_config=loss_fn_config)
                       if datums else {"n_datums": 0.0})
            sampler = tc.sync_and_get_sampler(s0 + 1)
            train_s = time.perf_counter() - t0_t                # forward_backward+optim+export+hot-load

            # EVAL AND CHECKPOINT ARE INSIDE THE PERIOD. They run between this optimizer update and the
            # next, so the wall clock between consecutive updates contains them; they are timed as
            # their own phases (0 on other steps) so `step` still decomposes. Definitions:
            # sdk/python/crusoe-post-training-cookbook/README.md#timing-metrics.
            # Both count updates: the eval labelled 20 scores exactly the policy saved as step-000020.
            # The eval is batch <updates>'s (upstream runs it before that batch), so none follows the last.
            updates = s0 + 1
            eval_s = ckpt_s = 0.0
            evm = None
            if schedule.evaluates_after(updates):
                t0_e = time.perf_counter()
                evm = ev.run(sampler, updates)
                eval_s = time.perf_counter() - t0_e
            if schedule.saves_after(updates):
                t0_c = time.perf_counter()
                checkpointer.save(_save_point(updates))
                ckpt_s = time.perf_counter() - t0_c

            step_s = time.perf_counter() - t0
            # Enforce the decomposition every step; one warning per run.
            _phase_row = {"timing_s/step": step_s, "timing_s/step_blocked_on_rollout": reward_wait,
                          "timing_s/step_kl_ref": kl_s if kl_mean is not None else 0.0,
                          "timing_s/step_train": train_s, "timing_s/step_eval": eval_s,
                          "timing_s/step_ckpt": ckpt_s}
            _bad = phases.check_decomposition(_phase_row)
            if _bad and not getattr(main, "_phase_warned", False):
                main._phase_warned = True
                print(f"[crusoe] PHASE MODEL BROKEN at step {s0}: {_bad}")
            mean_score = float(sum(scores) / max(1, len(scores)))
            print(f"[crusoe] step {s0}: score_mean={mean_score:+.3f} lr={sched.lr(s0):.2e} "
                  # n_datums is the baseline's key; a service that reports its own metric set
                  # instead (loss:sum / unmasked_tokens:sum) has none. Fall back to what we
                  # submitted so a healthy run does not print datums=0 and read as
                  # "training nothing" — it did.
                  f"temp={sched.temperature:.2f} "
                  f"datums={int(metrics.get('n_datums', len(datums)))} | "
                  + (f"kl={kl_mean:.4f} " if kl_mean is not None else "")
                  + f"step={step_s:.1f}s reward_wait={reward_wait:.1f}s"
                  f"(gen_wait={bt['gen_wait']:.1f}s score={bt['score']:.1f}s"
                  f" train={train_s:.1f}s"
                  + (f" eval={eval_s:.1f}s" if eval_s else "") + (" DRAIN" if is_drain else "")
                  + (f", zerofilled={rewards.last_zerofilled}" if getattr(
                      rewards, "last_zerofilled", 0) else "") + ")")
            if logger:
                logger.log({"train/score_mean": mean_score, "train/lr": sched.lr(s0),
                            "train/temperature": sched.temperature,
                            "perf/gen_tokens": gen_tokens, "timing_s/step": step_s,
                            "timing_s/reward_wait": reward_wait,
                            # Names in phases.py; definitions in the cookbook README, "Timing metrics".
                            "timing_s/step_blocked_on_rollout": reward_wait,
                            "timing_s/step_kl_ref": kl_s if kl_mean is not None else 0.0,
                            "timing_s/step_train": train_s,
                            "timing_s/step_eval": eval_s, "timing_s/step_ckpt": ckpt_s,
                            "timing_s/is_drain": 1.0 if is_drain else 0.0,
                            "timing_s/rollout_generate": bt["gen_wait"],
                            "timing_s/rollout_score": bt["score"],
                            "health/reward_groups_zerofilled": bt["zerofilled"],
                            # Deprecated aliases (phases.DEPRECATED), emitted for one release.
                            "timing_s/reward_bg": bt["gen_wait"] + bt["score"],
                            "timing_s/gen": bt["gen_wait"],
                            "timing_s/train_sync": train_s,
                            **({"train/kl:mean": kl_mean, "timing_s/kl_ref": kl_s}
                               if kl_mean is not None else {}),
                            **{f"train/{k}": v for k, v in metrics.items()},
                            **{f"train/{k}": v for k, v in shape_m.items()}}, step=s0)
            if logger and evm:
                logger.log(evm, step=updates)   # after the step's row: backends need steps in order
        for step in range(start_step, int(ro["num_rollout"])):
            t0 = time.perf_counter()
            prompts, gts = _render(next(data))
            # Foreground, and deliberately so: `next(data)` and `render_prompt` above run here too.
            # Together they are the ONLY part of the iteration that `step_s` measures and the phase
            # model does not name -- which is exactly the 1.4% residual in the
            # step = blocked + kl_ref + train reconciliation. Small today (tokenising one batch);
            # it is called out so nobody hunts that residual twice.
            # The renderer decides what ends a turn: empty under the chat template, the
            # turn opener under completion-style prompting. Passing it here is what stops a
            # base model continuing into a next turn it invented.
            futs = sampler.sample_batch(prompts, n, sched.sampling(step, _stops(sampler)))
            # PRE-SCORE: waiting + decoding + cluster-wide sandbox scoring all start the moment
            # this batch's generation resolves — i.e. during THIS iteration's training phase.
            pre = rewards.prescore(futs, [x for x in gts for _ in range(n)], tok)
            pending.append((_prep_pool.submit(_prepare, pre, prompts, step), prompts, gts, step))
            if len(pending) <= _depth:
                print(f"[crusoe] step {step}: pipeline warmup ({len(pending)}/{_depth} in flight) — "
                      f"submitted, no train")
                continue
            prep, prompts, gts, s0 = pending.popleft()         # train the OLDEST in-flight batch
            _train(prep, prompts, gts, s0, t0)
        # ONE-STEP-OFF DRAIN: the loop trains B_{t-1} while B_t generates, so when it ends the
        # last generated batch is still pending. Train it — `--steps N` means N trained steps,
        # not N-1 plus one full generation batch thrown away.
        # These rows are NOT loop periods (no batch is submitted, the pipeline is emptying), so they
        # carry timing_s/is_drain=1 and the harness leaves them out of every steady-state window.
        while pending:
            prep, prompts, gts, s0 = pending.popleft()
            _train(prep, prompts, gts, s0, time.perf_counter(), is_drain=True)
        _prep_pool.shutdown(wait=False)

        # THE SAVE POINT THIS RUN LEAVES BEHIND, outside every timed step. The per-step sampler refresh is
        # unnamed, so without it a run ends with nothing to resume or serve.
        # The resume checks above guarantee the loop trained at least one step, up to num_rollout.
        final_plan = FinalSave.from_recipe(tr)
        checkpointer.save_final(_save_point(int(ro["num_rollout"])), final_plan)
        if not final_plan.state:
            print("[crusoe] final state skipped (training.save_final: false)", flush=True)
        if not final_plan.sampler:
            print("[crusoe] final sampler skipped (training.export_final_sampler: false)", flush=True)
        if logger:
            logger.finish()
    finally:
        # Every way out, an error included, releases the session's nodes.
        _close_session(sc)


def _close_session(sc: ServiceClient) -> None:
    """Release the session's nodes now rather than at lease expiry, whether the run succeeded or not.
    Best-effort: a close that fails leaves the session to its lease, and must not mask the run's own error."""
    try:
        sc.close()
    except Exception as error:  # noqa: BLE001 — see docstring
        print(f"[crusoe] WARNING: session close failed, the lease will reclaim it: {error}", flush=True)
        return
    print("[crusoe] session closed")


if __name__ == "__main__":
    main()
