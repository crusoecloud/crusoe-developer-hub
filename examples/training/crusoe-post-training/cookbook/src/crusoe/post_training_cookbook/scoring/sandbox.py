import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time

# ── Resource limits via a bash `ulimit` prefix INSTEAD of subprocess preexec_fn. ──
# preexec_fn forces CPython off the fast posix_spawn/lock-free path onto a fork() that
# holds a lock and runs Python code in the child → subprocess spawning SERIALIZES across
# the reward thread pool (benchmarked ~240 spawns/s w/ preexec vs ~860 without, and the
# preexec path DEGRADES as workers grow = the thrash that made 384 workers worse than 64).
# Setting the identical CPU/mem/nproc limits in the child shell keeps every sandbox
# guarantee while letting CPython use the fast spawn path → ~3.4x spawn throughput, flat.
# NOTE: spawns are only ~4-16s/step; the reward step is ~155s, so execution (timeout
# slow programs + oversubscription) dominates.
# Limits are config-driven via env (recipe `reward:` -> scoring.batch.reward_env -> SANDBOX_*),
# read PER CALL rather than at import: `scoring/__init__` imports this module before any
# driver code has exported the env, so import-time constants froze the defaults and every
# `reward.*` limit was dead config on the local path. Defaults match the prior hardcoded values.
# RLIMIT_CPU caps runaway programs (easy/mid solutions run <1s); RLIMIT_AS is virtual
# memory; RLIMIT_NPROC is the fork-bomb guard; SANDBOX_TIMEOUT is the subprocess wall-clock kill.
_DEFAULTS = {"SANDBOX_CPU_SEC": "3", "SANDBOX_MEM_MB": "256", "SANDBOX_NPROC": "64", "SANDBOX_TIMEOUT": "3"}


def limits() -> dict:
    """The sandbox limits in force right now, from the env (see _DEFAULTS for the keys)."""
    cpu_sec, mem_mb, nproc, timeout = (os.environ.get(k, v) for k, v in _DEFAULTS.items())
    return {"cpu_sec": int(cpu_sec), "mem_kb": int(mem_mb) * 1024, "nproc": int(nproc),
            "timeout": float(timeout)}


# argv: bash -c <prog> $0 $1  → $0="sbx", $1=script path; `exec` replaces bash so limits
# carry to python3 with no extra resident process.
# -X int_max_str_digits=0 lifts CPython's 4300-digit int<->str cap (3.11+) for the CHILD
# only: a hot-temp model can emit a many-thousand-digit integer and int()/repr() on it
# raised ValueError, killing the run mid-rollout. It used to be
# sys.set_int_max_str_digits(0) at reward import, which disabled the DoS guard in every
# process that imported scoring/ — driver included.
# RLIMIT_NPROC counts every task of the REAL UID, not the sandbox's: a flat `-u 64` made
# `threading.Thread` (the big-stack idiom of deep-recursion solutions) fail with "can't
# start new thread" whenever the driver already had >64 threads — same solution, different
# box, different reward. So `nproc` is HEADROOM: the cap is the system-wide task count at
# spawn (/proc/loadavg, 4th field, no extra process) plus nproc — a fork bomb still hits a
# ceiling within nproc of where it started, and an honest thread never does.
def nproc_headroom_prefix(nproc: int) -> str:
    """The `ulimit -u` clause, as HEADROOM over the box's current task count.

    Public so a remote sandbox front-end can reuse the identical clause: a flat `-u N`
    fails whenever the host already runs N tasks, which makes the same solution score
    differently on a busy box. See the comment above for the measurement.
    """
    return (f"read -r _ _ _ _pr _ < /proc/loadavg; "
            f"ulimit -u $(( ${{_pr#*/}} + {nproc} )) 2>/dev/null; ")


def _wrap(lim: dict) -> str:
    return (f"read -r _ _ _ _pr _ < /proc/loadavg; "
            f"ulimit -t {lim['cpu_sec']} -v {lim['mem_kb']} "
            f"-u $(( ${{_pr#*/}} + {lim['nproc']} )) 2>/dev/null; "
            "exec python3 -X int_max_str_digits=0 \"$1\"")


# The child gets an ALLOWLISTED env, not the driver's: model-generated code otherwise runs
# with HF_TOKEN / WANDB_API_KEY / GITLAB_TOKEN in os.environ for free. PATH stays so the same
# python3 resolves; HOME/TMPDIR point into the per-run dir the parent deletes.
_ENV_PASSTHROUGH = ("PATH", "LANG", "LC_ALL", "PYTHONHASHSEED")


def child_env(tmpdir: str) -> dict:
    env = {k: os.environ[k] for k in _ENV_PASSTHROUGH if k in os.environ}
    env.update(HOME=tmpdir, TMPDIR=tmpdir, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    # ONE BLAS THREAD, OR `import numpy` DIES UNDER THE ADDRESS-SPACE CAP. OpenBLAS sizes its
    # thread pool from cpu_count at import and allocates a buffer per thread; on a 176-core
    # node that is more than RLIMIT_AS allows, so every solution or harness that imports
    # numpy exits 1 with "OpenBLAS error: Memory allocation still failed" — and a grader
    # reads exit 1 as a wrong answer. This scored 0/68 correct on a Qwen3.6-35B deepcoder
    # step whose harness imports numpy, and had been doing so silently since
    # the allowlist replaced the inherited environment. Solutions are single-threaded anyway.
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


# Fixed file names inside the per-run temp dir. The harness is the entrypoint and does
# `import solution`; sys.path[0] is the script's directory, so the plain module name
# resolves without any path fiddling.
SOLUTION_FILE = "solution.py"
HARNESS_FILE = "harness.py"


def _write_run_dir(code: str, harness: str | None) -> tuple[str, str]:
    """Fresh temp dir with solution.py (+ harness.py). Returns (tmpdir, entry file)."""
    tmpdir = tempfile.mkdtemp(prefix="sbx-")
    with open(f"{tmpdir}/{SOLUTION_FILE}", "w") as f:
        f.write(code)
    entry = SOLUTION_FILE
    if harness is not None:
        with open(f"{tmpdir}/{HARNESS_FILE}", "w") as f:
            f.write(harness)
        entry = HARNESS_FILE
    return tmpdir, entry


def _popen(tmpdir: str, entry: str, lim: dict) -> subprocess.Popen:
    # Own session so the wall-clock kill can take the whole process GROUP: subprocess's
    # timeout kills only the direct child, and a `sleep 300` grandchild was reparented to
    # init with its own RLIMIT_AS — thousands of rollouts leaked those on the driver host.
    return subprocess.Popen(
        ["bash", "-c", _wrap(lim), "sbx", entry],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, cwd=tmpdir, env=child_env(tmpdir), start_new_session=True)


def kill_group(p: subprocess.Popen) -> None:
    """SIGKILL the child's whole process group (it is its own session — see _popen)."""
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        p.wait(timeout=1.0)
    except Exception:  # noqa: BLE001 - best effort; the group is already SIGKILLed
        pass


# `timeout` is the wall-clock cap, matched to the CPU rlimit above.
def run(code: str, stdin: str = "", timeout: float | None = None,
        harness: str | None = None) -> tuple[str, int]:
    """Execute code in a resource-limited subprocess. Returns (stdout, returncode).
    Any failure (timeout, OOM, crash) returns ('', -1).

    `code` is written to solution.py in a fresh temp dir, which is also the child's cwd.
    With `harness` given, it is written to harness.py beside it and becomes the
    entrypoint (it `import solution`s); otherwise solution.py runs directly. Two files
    rather than one: whatever the harness knows about the grading must not be readable
    through the solution's own `__file__` (see reward.build_fn_harness).

    Limits are applied via a bash `ulimit` wrapper rather than subprocess's preexec_fn,
    which serializes spawning under CPython's fork-lock (the old reward-step bottleneck).
    This is NOT isolation: same uid, host namespaces, network — see the README."""
    lim = limits()
    if timeout is None:
        timeout = lim["timeout"]
    tmpdir, entry = _write_run_dir(code, harness)
    try:
        p = _popen(tmpdir, entry, lim)
        try:
            out, _ = p.communicate(stdin, timeout=timeout)
            return out, p.returncode
        except subprocess.TimeoutExpired:
            kill_group(p)
            return "", -1
    except Exception:  # noqa: BLE001 - any spawn failure is "did not run"
        return "", -1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


class Session:
    """A resource-limited child the PARENT drives over stdin/stdout, one line at a time,
    under one wall-clock deadline for the whole conversation. This is how the HumanEval
    grader keeps its `check()` in the parent: the child only ever answers "what does the
    candidate return for these args" — see reward.eval_humaneval."""

    def __init__(self, code: str, harness: str, timeout: float | None = None):
        lim = limits()
        self._deadline = time.monotonic() + (lim["timeout"] if timeout is None else timeout)
        self._tmpdir, entry = _write_run_dir(code, harness)
        self._p = _popen(self._tmpdir, entry, lim)
        self._pump: threading.Thread | None = None

    def ask(self, line: str) -> str | None:
        """Send one line, return the child's next stdout line (None on death/deadline)."""
        remaining = self._deadline - time.monotonic()
        if remaining <= 0 or self._p.poll() is not None:
            return None
        got: list = []

        def _read():
            got.append(self._p.stdout.readline())

        t = threading.Thread(target=_read, daemon=True)
        try:
            self._p.stdin.write(line.rstrip("\n") + "\n")
            self._p.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            return None
        t.start()
        t.join(remaining)
        if t.is_alive() or not got or not got[0]:
            kill_group(self._p)
            return None
        return got[0].rstrip("\n")

    def close(self) -> None:
        kill_group(self._p)
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
