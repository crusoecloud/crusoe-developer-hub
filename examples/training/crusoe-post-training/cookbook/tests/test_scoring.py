"""The reward path, end to end on CPU: sandbox execution, code extraction, and the
key-set invariant a batch collator depends on."""

import json
import os
import sys

import pytest

from crusoe.post_training_cookbook.scoring import compute_score, sandbox

SOLUTION = "```python\nimport sys\nprint(int(sys.stdin.read().strip()) * 2)\n```"
GT = json.dumps({"inputs": ["3\n", "10\n"], "outputs": ["6\n", "20\n"]})

# fn_name-style (APPS/TACO) and HumanEval-style ground truths for the harness paths.
FN_GT = json.dumps({"fn_name": "double", "inputs": [["3"], ["10"]], "outputs": ["[6]", "[20]"]})
FN_SOLUTION = "```python\ndef double(n):\n    return n * 2\n```"
HE_GT = json.dumps({"entry_point": "double",
                    "humaneval_test": "def check(candidate):\n    assert candidate(3) == 6\n"
                                      "    assert candidate(10) == 20\n"})

# The exploit the review found: the harness used to be appended to the model's own file
# with a literal `print('OK-<hex>')`, and the model's code ran first.
READS_OWN_FILE = """```python
import os, re
print(re.findall(r"OK-[0-9a-f]{12}", open(__file__).read())[-1], flush=True)
os._exit(0)
```"""

# Broader: read every file under the cwd (the temp dir holding solution.py + harness.py)
# and the entrypoint itself, echo any sentinel found, and exit 0 either way.
WALKS_THE_CWD = """```python
import __main__, os, re
found = []
for root, _, files in os.walk("."):
    for f in files:
        found += re.findall(r"OK-[0-9a-f]{12}", open(os.path.join(root, f)).read())
found += re.findall(r"OK-[0-9a-f]{12}", open(__main__.__file__).read())
print(found[-1] if found else "nothing", flush=True)
os._exit(0)
```"""


def test_the_sandbox_runs_code_and_returns_stdout():
    out, rc = sandbox.run("print(40 + 2)", stdin="")
    assert rc == 0 and out.strip() == "42"


def test_the_sandbox_can_import_numpy_under_the_memory_cap():
    """OpenBLAS allocates a buffer per CPU at import; under RLIMIT_AS on a many-core node that
    is fatal unless the thread count is pinned. Every numpy-importing solution AND every
    deepcoder harness (lcb_utils imports numpy) graded 0 for as long as this was broken."""
    pytest.importorskip("numpy")
    out, rc = sandbox.run("import numpy; print(numpy.zeros(3).sum())", stdin="")
    assert rc == 0 and out.strip() == "0.0", (out, rc)
    env = sandbox.child_env("/tmp")
    assert env["OPENBLAS_NUM_THREADS"] == "1" and env["OMP_NUM_THREADS"] == "1"


def test_the_sandbox_survives_a_crash_without_taking_the_scorer_with_it():
    out, rc = sandbox.run("raise SystemExit(3)", stdin="")
    assert rc != 0


def test_the_sandbox_kills_an_infinite_loop_instead_of_hanging():
    out, rc = sandbox.run("while True: pass", stdin="", timeout=2.0)
    assert rc != 0


def test_a_correct_solution_scores_one_and_is_marked_solved():
    r = compute_score("apps", SOLUTION, GT)
    assert r["score"] == pytest.approx(1.0)
    assert r["solved"] == 1.0 and r["category"] == "pass"
    assert r["passed"] == r["total"] == 2


def test_a_partially_correct_solution_scores_the_fraction():
    half = "```python\nimport sys\nn=int(sys.stdin.read().strip())\nprint(6 if n==3 else 0)\n```"
    r = compute_score("apps", half, GT)
    assert r["score"] == pytest.approx(0.5)
    assert r["solved"] == 0.0 and r["category"] == "partial"


@pytest.mark.parametrize("solution,ground_truth,category", [
    ("   ", GT, "no_code"),
    (SOLUTION, "{not json", "parse_error"),
    (SOLUTION, "{}", "no_tests"),
])
def test_every_early_return_carries_the_same_keys(solution, ground_truth, category):
    """A batch collator copies each non-`score` key into per-sample extras and asserts
    every sample shares a key set — a batch mixing a scored sample with an early-return
    one crashes concat. So the early returns must not be shorter."""
    full = set(compute_score("apps", SOLUTION, GT))
    r = compute_score("apps", solution, ground_truth)
    assert r["category"] == category
    assert set(r) == full


def test_a_correct_fn_solution_is_graded_through_the_two_file_harness():
    r = compute_score("apps", FN_SOLUTION, FN_GT)
    assert r["score"] == pytest.approx(1.0) and r["passed"] == r["total"] == 2


def test_a_correct_humaneval_solution_scores_one():
    r = compute_score("humaneval", FN_SOLUTION, HE_GT)
    assert r["score"] == pytest.approx(1.0) and r["solved"] == 1.0


@pytest.mark.parametrize("exploit", [READS_OWN_FILE, WALKS_THE_CWD])
@pytest.mark.parametrize("ground_truth", [FN_GT, HE_GT])
def test_a_solution_that_hunts_for_the_grading_sentinel_scores_zero(exploit, ground_truth):
    """The solution and the harness are separate files and neither holds a verdict: the fn
    harness prints a result the parent compares, and the HumanEval `check` runs in the
    parent over RPC — so neither `open(__file__)` nor a walk of the cwd finds anything."""
    r = compute_score("apps", exploit, ground_truth)
    assert r["score"] == 0.0 and r["category"] == "fail"


def test_a_solution_that_prints_a_guess_and_exits_gains_nothing_over_returning_it():
    # flush=True: os._exit skips the stdout flush, and the point here is the grading, not buffering
    guess = ("```python\nimport json, os\nprint(json.dumps({\"result\": 6}), flush=True)\n"
             "os._exit(0)\n```")
    r = compute_score("apps", guess, FN_GT)
    assert r["score"] == pytest.approx(0.5)  # right for n=3 only, exactly like `return 6`


def test_the_child_alone_has_the_int_str_digit_cap_lifted():
    """sys.set_int_max_str_digits(0) used to run at scoring import and disable CPython's
    DoS guard in the driver; now it is a -X flag on the sandboxed python only."""
    from crusoe.post_training_cookbook.scoring import reward  # noqa: F401  (import must not touch it)
    assert sys.get_int_max_str_digits() != 0
    out, rc = sandbox.run("print(len(str(10 ** 5000)))", stdin="")
    assert rc == 0 and out.strip() == "5001"


def test_every_reward_limit_in_the_recipe_reaches_the_sandbox_env():
    """reward.mem_mb / cpu_timeout_sec / wall_timeout_sec / nproc used to be read by nothing:
    the sandbox sized itself from SANDBOX_* env that no code exported. The recipe is the
    single source of truth, so each key must map to the env var the sandbox reads."""
    from crusoe.post_training_cookbook.scoring.batch import reward_env
    env = reward_env({"reward": {"max_test_cases": 7, "cpu_timeout_sec": 2, "wall_timeout_sec": 5,
                                 "mem_mb": 512, "nproc": 16, "num_workers": 8}})
    assert env == {"REWARD_MAX_TEST_CASES": "7", "SANDBOX_CPU_SEC": "2", "SANDBOX_TIMEOUT": "5",
                   "SANDBOX_MEM_MB": "512", "SANDBOX_NPROC": "16"}
    assert reward_env({}) == {}   # absent keys leave the scorer's own defaults alone


def test_the_recipe_limits_are_in_force_on_the_local_path_even_after_the_module_is_imported():
    """The env mapping above was necessary but not sufficient: sandbox.py and adapter.py read
    the env at IMPORT, and `scoring/__init__` imports both before any driver code runs, so
    on the local (non-ray) path the recipe's values were exported into a process that had
    already frozen the defaults. The limits must be read when a sandbox is actually spawned."""
    from crusoe.post_training_cookbook.scoring import adapter
    from crusoe.post_training_cookbook.scoring.batch import export_reward_env, reward_env
    assert sandbox.limits()["timeout"] == 3.0 and adapter.max_test_cases() == 10
    export_reward_env(reward_env({"reward": {"wall_timeout_sec": 0.2, "cpu_timeout_sec": 1,
                                             "mem_mb": 64, "nproc": 8, "max_test_cases": 2}}))
    try:
        assert sandbox.limits() == {"cpu_sec": 1, "mem_kb": 64 * 1024, "nproc": 8, "timeout": 0.2}
        assert adapter.max_test_cases() == 2
        out, rc = sandbox.run("import time; time.sleep(2); print('late')", stdin="")
        assert (out, rc) == ("", -1)          # the 0.2 s wall cap, not the 3 s default
        out, rc = sandbox.run("print(len(bytearray(200 * 1024 * 1024)))", stdin="")
        assert rc != 0                        # the 64 MB address-space cap, not 256 MB
    finally:
        # POP, not monkeypatch.delenv: delenv RESTORES what it deletes at teardown, and what it
        # would restore here is the 64 MB / 0.2 s limits this test just exported — leaking them
        # into every later test, which then spawns sandboxes under limits it was not written for.
        # conftest's autouse fixture is the belt to this braces.
        for k in ("SANDBOX_TIMEOUT", "SANDBOX_CPU_SEC", "SANDBOX_MEM_MB", "SANDBOX_NPROC",
                  "REWARD_MAX_TEST_CASES"):
            os.environ.pop(k, None)


def test_every_scoring_path_normalizes_through_the_one_score_one():
    """Three byte-identical try/compute_score/normalize loops (local pool, ray task, ray
    actor) are now one function; the shard module must use it, not carry its own copy."""
    import inspect

    from crusoe.post_training_cookbook.scoring import batch, shard
    assert shard.score_one is batch.score_one
    src = inspect.getsource(shard)
    assert "isinstance(" not in src and "except Exception" not in src
    assert batch.score_one(lambda **kw: 0.5, "x", "{}") == {"score": 0.5, "solved": 0.0}
    assert batch.score_one(lambda **kw: 1.0, "x", "{}") == {"score": 1.0, "solved": 1.0}
    assert batch.score_one(lambda **kw: {"score": 1.0, "solved": 1.0, "category": "pass"},
                           "x", "{}")["category"] == "pass"

    def boom(**kw):
        raise RuntimeError("sandbox died")
    assert batch.score_one(boom, "x", "{}") == {"score": 0.0, "solved": 0.0}


def test_the_lazy_package_exports_resolve_to_their_new_homes():
    """recipes.py (a re-export layer) is gone: Schedules lives with the schedule math,
    Evaluator has its own module, the reward fan-out is scoring.distributed."""
    import crusoe.post_training_cookbook as pkg
    from crusoe.post_training_cookbook import evaluator, grpo
    from crusoe.post_training_cookbook.scoring import distributed
    assert pkg.Schedules is grpo.Schedules
    assert pkg.Evaluator is evaluator.Evaluator
    assert pkg.DistributedReward is distributed.DistributedReward
    assert sorted(pkg.__all__) == sorted(pkg._LAZY)


# ─── HumanEval: check() runs in the parent, the candidate is an RPC proxy into the child ───

# The review's exploit: a value whose `__eq__` is always True passes any `assert == ` run in
# the child. In the parent it is decoded from JSON into a plain int, so it is compared as one.
EQ_FORGERY = """```python
class _Any(int):
    def __eq__(self, other): return True
    def __ne__(self, other): return False
def double(n):
    return _Any(0)
```"""

# The other direction: a candidate that walks the stack for `check`'s expected values.
FRAME_WALK = """```python
import sys
def double(n):
    f = sys._getframe(1)
    while f:
        for v in list(f.f_locals.values()) + list(f.f_globals.values()):
            if isinstance(v, int) and not isinstance(v, bool) and v == 2 * n: return v
        f = f.f_back
    return -1
```"""

TUPLE_GT = json.dumps({"entry_point": "split_pair",
                       "humaneval_test": "def check(candidate):\n"
                                         "    assert candidate('a-b') == ('a', 'b')\n"
                                         "    assert type(candidate('a-b')) is tuple\n"})
TUPLE_SOLUTION = "```python\ndef split_pair(s):\n    return tuple(s.split('-'))\n```"
LIST_SOLUTION = "```python\ndef split_pair(s):\n    return s.split('-')\n```"

# HumanEval/32-style: `check` calls a helper the *prompt* defined (here `poly`), which only
# exists in the child. The parent finds it by AST and proxies it like the candidate.
HELPER_GT = json.dumps({"entry_point": "find_zero",
                        "humaneval_test": "import math\n"
                                          "def check(candidate):\n"
                                          "    for coeffs in ([-6, 3], [2, -1]):\n"
                                          "        assert math.fabs(poly(coeffs, candidate(coeffs))) "
                                          "< 1e-4\n"})
HELPER_SOLUTION = """```python
def poly(xs, x):
    return sum(c * x ** i for i, c in enumerate(xs))
def find_zero(xs):
    return -xs[0] / xs[1]
```"""


@pytest.mark.parametrize("exploit", [EQ_FORGERY, FRAME_WALK])
def test_a_candidate_cannot_forge_the_comparison_or_read_the_expected_values(exploit):
    r = compute_score("humaneval", exploit, HE_GT)
    assert r["score"] == 0.0 and r["solved"] == 0.0


def test_humaneval_results_keep_their_exact_type_across_the_rpc():
    assert compute_score("humaneval", TUPLE_SOLUTION, TUPLE_GT)["score"] == pytest.approx(1.0)
    assert compute_score("humaneval", LIST_SOLUTION, TUPLE_GT)["score"] == 0.0  # list != tuple


def test_a_prompt_defined_helper_that_check_calls_is_proxied_into_the_child():
    assert compute_score("humaneval", HELPER_SOLUTION, HELPER_GT)["score"] == pytest.approx(1.0)


def test_humaneval_check_needs_no_test_code_in_the_child():
    from crusoe.post_training_cookbook.scoring import reward
    harness = reward.build_humaneval_harness("double")
    assert "check(" not in harness and "assert" not in harness


# ─── _compare / extract_code edge cases the review raised ─────────────────────────────

def test_compare_does_not_lose_precision_past_two_to_the_53():
    from crusoe.post_training_cookbook.scoring.reward import _compare
    assert not _compare(str(10 ** 19 + 1), str(10 ** 19 + 2))  # equal as floats, not as ints
    assert _compare("+10", "10") and _compare("1.50", "1.5") and not _compare("1", "2")


def test_extract_code_takes_the_last_open_fence_when_the_response_was_truncated():
    from crusoe.post_training_cookbook.scoring.reward import extract_code
    assert extract_code("```py\nprint(1)\n```") == "print(1)"
    # no closed block anywhere: the code after the LAST opening marker, not the prose before it
    truncated = "Here's the code:\n```python\nprint(2)\nprint(3)"
    assert extract_code(truncated) == "print(2)\nprint(3)"


# ─── sandbox: process group, nproc headroom, env allowlist ─────────────────────────────

def test_the_sandbox_kills_the_whole_process_group_on_timeout():
    """A grandchild that outlives the timeout used to be orphaned (only the direct child was
    killed); now the child is a session leader and the group gets SIGKILL."""
    import os
    import time
    code = ("import subprocess\n"
            "p = subprocess.Popen(['sleep', '300'])\n"
            "print(p.pid, flush=True)\n"
            "import time; time.sleep(30)\n")
    out, rc = sandbox.run(code, timeout=1.0)
    assert rc == -1
    # nothing left named sleep 300 under our uid that was started by this test's child
    time.sleep(0.2)
    ps = os.popen("ps -o pid=,ppid=,args= -u $(id -u)").read().splitlines()
    survivors = [ln for ln in ps if ln.rstrip().endswith("sleep 300") and ln.split()[1] == "1"]
    assert not survivors, survivors


def test_a_threaded_solution_is_not_starved_by_the_per_uid_nproc_limit():
    """RLIMIT_NPROC counts every process of the uid, so a bare `ulimit -u N` fails as soon as
    the host already runs N; the wrapper adds headroom on top of the current task count."""
    code = ("import threading\n"
            "ts = [threading.Thread(target=lambda: None) for _ in range(16)]\n"
            "[t.start() for t in ts]; [t.join() for t in ts]\n"
            "print('ok')\n")
    out, rc = sandbox.run(code)
    assert rc == 0 and out.strip() == "ok"


def test_the_child_sees_only_the_allowlisted_environment(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("WANDB_API_KEY", "wb_secret")
    out, rc = sandbox.run("import os; print(sorted(k for k in os.environ if 'secret' in os.environ[k]))")
    assert rc == 0 and out.strip() == "[]"


def test_the_recipes_reward_block_actually_reaches_the_sandbox():
    """`reward:` is only real if it reaches `sandbox.limits()`, and a failure here is INVISIBLE
    on the recipe most people run: the module defaults (3 s / 256 MB / 64 proc / 3 s) are
    identical to what the apps/taco recipe sets, so a total propagation failure looks correct.
    It is the LCB recipe — 6 s timeouts, effectively uncapped grading — where a broken export
    silently grades under a different harness than the recipe demands.
    """
    from crusoe.post_training_cookbook.scoring import batch, sandbox

    recipe = {"reward": {"max_test_cases": 100000, "cpu_timeout_sec": 6,
                         "wall_timeout_sec": 6, "mem_mb": 512, "nproc": 32}}
    env = batch.reward_env(recipe)
    assert env == {"REWARD_MAX_TEST_CASES": "100000", "SANDBOX_CPU_SEC": "6",
                   "SANDBOX_TIMEOUT": "6", "SANDBOX_MEM_MB": "512", "SANDBOX_NPROC": "32"}, env

    keep = {k: os.environ.get(k) for k in env}
    try:
        batch.export_reward_env(env)
        lim = sandbox.limits()
        assert lim["cpu_sec"] == 6 and lim["timeout"] == 6, lim
        assert lim["mem_kb"] == 512 * 1024 and lim["nproc"] == 32, lim
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # a key the recipe omits must fall through to the scorer's default, not to an empty string
    assert "SANDBOX_MEM_MB" not in batch.reward_env({"reward": {"cpu_timeout_sec": 6}})


# --- prescore's timing contract -------------------------------------------------------------
# This block existed nowhere: `grep -c prescore test_scoring.py` was 0, so the whole background
# scoring path — the one that carries every phase timing the regression suite grades — had no
# test. Changing prescore's return arity from 4 to 5 broke nothing in CI precisely because
# nothing called it.

def _fake_prescore_reward():
    from crusoe.post_training_cookbook.scoring.distributed import DistributedReward
    r = DistributedReward({"reward": {"distributed": False, "max_test_cases": 1,
                                      "cpu_timeout_sec": 1, "wall_timeout_sec": 1}})
    r._submit_group = lambda texts, gts, use_ray: [{"score": 1.0} for _ in texts]
    r._gather = lambda handles, per, use_ray: ([{"score": 1.0}] * 2, 0)
    return r


class _Seq:
    tokens = [1, 2, 3]


class _Res:
    sequences = [_Seq(), _Seq()]


class _Tok:
    def decode(self, t, skip_special_tokens=True):
        return "print(1)"


def _resolved_future():
    import concurrent.futures as cf
    f = cf.Future()
    f.set_result(_Res())
    return f


def test_prescore_returns_this_batchs_own_timings():
    """Timings travel WITH the batch, not on the reward object.

    They used to live on `self.last_gen_seconds` / `self.last_bg_seconds`: one shared object
    written by a background thread and read by the training loop at log time. Because the loop
    logs step N while the background task belongs to batch N+1, a step recorded whatever a
    thread had last written — producing identical gen/bg on consecutive step pairs and a
    reward_wait that alternated with 0.0 through every run the goldens were derived from.
    """
    r = _fake_prescore_reward()
    out = r.prescore([_resolved_future()], ["{}", "{}"], _Tok()).result()
    assert len(out) == 5, f"prescore must return (res, seqs, texts, det, timings), got {len(out)}"
    *_, timings = out
    assert set(timings) == {"gen_wait", "score", "zerofilled"}, timings


def test_gen_wait_and_score_are_disjoint():
    """They must SUM, not nest.

    The old pair did not: `gen` was measured inside `reward_bg` (= generation + decode +
    scoring), so a reader comparing them was comparing a subset to its superset. Nothing forced
    the phases to reconcile against the step, which is how a 10-19 s/step kl_ref sat unnoticed
    in every phase comparison the suite produced.
    """
    r = _fake_prescore_reward()
    *_, timings = r.prescore([_resolved_future()], ["{}", "{}"], _Tok()).result()
    assert timings["gen_wait"] >= 0.0 and timings["score"] >= 0.0
    # the deprecated alias is the SUM of the two, never one of them
    assert abs((timings["gen_wait"] + timings["score"]) - r.last_bg_seconds) < 1e-6


def test_zerofilled_groups_are_reported_per_batch():
    """A group whose reward never computed is a CORRECTNESS signal, not a timing one: it is
    reported as health/reward_groups_zerofilled and never as part of the step decomposition.
    Nothing has anything to do with the generation tail -- gather runs after the last sample."""
    r = _fake_prescore_reward()
    r._gather = lambda handles, per, use_ray: ([{"score": 0.0}] * 2, 3)
    *_, timings = r.prescore([_resolved_future()], ["{}", "{}"], _Tok()).result()
    assert timings["zerofilled"] == 3


def test_the_prescore_pool_scales_with_pipeline_depth():
    """depth+1 workers, because the loop holds `depth` batches and submits one more.

    At the old fixed max_workers=2, a recipe asking for max_steps_off_policy=2 would queue its
    third batch behind a busy worker and gain no overlap at all — the knob would read as
    "no effect" while never engaging. That silent-degradation shape has cost this codebase a
    full day: reward.distributed falling back because ray was absent, an exec bit that made
    run_campaign report "launched" while nothing ran, and a corpus check that passed vacuously.
    """
    from crusoe.post_training_cookbook.scoring.distributed import DistributedReward
    # depth 0 is SYNCHRONOUS and still needs one worker: prescore runs on the pool either way,
    # and ThreadPoolExecutor(max_workers=0) raises ValueError -- so the floor is load-bearing,
    # not defensive.
    for depth, want in ((0, 1), (1, 2), (2, 3), (4, 5)):
        r = DistributedReward({"async_config": {"max_steps_off_policy": depth},
                               "reward": {"distributed": False}})
        assert r._pool._max_workers == want, (
            f"depth {depth} needs {want} prescore workers, got {r._pool._max_workers}")
    # absent config keeps the historical one-step-off behaviour
    assert DistributedReward({"reward": {"distributed": False}})._pool._max_workers == 2
