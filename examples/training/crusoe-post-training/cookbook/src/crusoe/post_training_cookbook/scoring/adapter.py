"""compute_score(data_source, solution_str, ground_truth) -> {"score": ..., ...}: the
per-sample scoring entry point over the sandbox scorer in reward.py.

    extract_code() -> parse_test_cases(ground_truth) -> eval_one() in the ulimit sandbox.

Pure pass-rate scoring. Length shaping (DAPO overlong penalty / truncation zeroing) is not
done here — the driver applies it in `grpo.shape_overlong`, where the exact stop reason is
known. Every return path emits the SAME key set so batched callers can concat rows.
"""

import json
import os

# reward.py sits beside this file, so ray workers need no sys.path manipulation. The
# sandbox sizes its limits from the SANDBOX_* env vars scoring.batch.reward_env exports.
from . import reward as _r


def max_test_cases() -> int:
    """Read per call, not at import: the package imports this module before the driver
    has exported the recipe's `reward.max_test_cases` (see sandbox.limits)."""
    return int(os.environ.get("REWARD_MAX_TEST_CASES", "10"))


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """Rule-based reward, dispatched on `data_source` — the recipe's `reward.kind`.

    `code`   — fraction of sampled test cases the generated code passes (the rest of this
               function).
    `ifeval` — verifiable instruction-following constraints (ifeval.py). A different task with
               a different label shape and no sandbox at all; sharing this entry point is what
               lets the batching, the thread pool and the ray fan-out stay task-agnostic.
    `gsm8k`  — one number, compared (gsm8k.py). Pure python like `ifeval`, and for the same
               reason it needs no pool: the check is a regex and a Decimal compare.

    AN UNKNOWN KIND FALLS THROUGH TO `code`, which is the historical default and cannot be
    changed here without retiring every recipe that predates `reward.kind` (they omit it, and
    `score_one` supplies "code"). So a TYPO in `reward.kind` is graded by the sandbox scorer
    and does NOT crash: a non-code label decodes, carries no `inputs`, and every sample
    scores 0 with category `no_tests`. That is the failure to look for when a new task's
    reward is pinned at zero — the categories name it, the score alone does not.

    Returns a dict so the category is logged too.
    """
    if data_source == "ifeval":
        from .ifeval import score_if
        return score_if(solution_str, ground_truth)
    if data_source == "gsm8k":
        from .gsm8k import score_gsm8k
        return score_gsm8k(solution_str, ground_truth)
    # Every return path MUST emit the SAME key set. A batch collator copies each
    # non-"score" key into per-sample extras and asserts all
    # samples share identical keys — a batch mixing a coded sample (has passed/
    # total) with a no-code sample (missing them) crashes concat. So the early
    # returns carry passed=0, total=0 too.
    code = _r.extract_code(solution_str)
    if not code.strip():
        return {"score": 0.0, "category": "no_code", "passed": 0, "total": 0, "solved": 0.0}

    try:
        io = json.loads(ground_truth or "{}")
    except (json.JSONDecodeError, TypeError):
        return {"score": 0.0, "category": "parse_error", "passed": 0, "total": 0, "solved": 0.0}

    tests = _r.parse_test_cases(io, max_cases=max_test_cases())
    if not tests:
        return {"score": 0.0, "category": "no_tests", "passed": 0, "total": 0, "solved": 0.0}

    # CONCURRENT tests (external review: the top perf lever). eval_one is a subprocess
    # with a 3s cap; strictly serial, one bad sequence cost ~30s and the batch tail WAS
    # that sequence. Threads only wait on subprocesses (GIL released), so a small pool
    # cuts the tail without oversubscribing the 1-CPU shard actors. NO early exit:
    # `score` is the fraction of tests passed, so every test must run.
    if len(tests) > 1:
        import concurrent.futures as _cf
        with _cf.ThreadPoolExecutor(max_workers=min(4, len(tests))) as _pool:
            passed = sum(_pool.map(lambda t: _r.eval_one(code, t), tests))
    else:
        passed = sum(_r.eval_one(code, t) for t in tests)
    score = passed / len(tests)
    category = "pass" if score == 1.0 else ("partial" if score > 0.0 else "fail")
    # solved = binary pass@1 signal (all test cases pass). Evaluation aggregates this numeric
    # key into val-aux/*/solved/mean@2 (eval pass@1) + best@2 (pass@2).
    return {"score": score, "category": category, "passed": passed, "total": len(tests),
            "solved": 1.0 if score == 1.0 else 0.0}
