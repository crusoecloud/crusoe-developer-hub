"""Test-wide isolation for the sandbox/reward limit env.

`sandbox.limits()` and `adapter.max_test_cases()` read `SANDBOX_*` / `REWARD_*` PER CALL — that
is the fix this suite exists to pin (the values used to be frozen at import, so a recipe's
limits never reached the local path). The cost of reading per call is that one test's exported
limits are the next test's defaults, and the leak is silent: a later test still passes, just
under a 64 MB address space and a 0.2 s wall clock it was not written for.

It also breaks tests outright depending on the machine — 16 threads x 8 MB of stack VA do not
fit in 64 MB, so `test_a_threaded_solution_is_not_starved_by_the_per_uid_nproc_limit` fails
where RLIMIT_STACK is 8/4/2 MB and passes at 1 MB (reproduced here with a trailing probe).

`monkeypatch.delenv` cannot undo it: it RESTORES what it deletes, and by teardown the value it
restores is the exported one. So the reset belongs here, once, rather than in each test's
`finally`.

THIS DIRECTORY IS SELF-CONTAINED: every module here needs only the installed
`crusoe.post_training_cookbook` and its dev dependencies, so the package's suite runs against the wheel
alone. The tests that join a shipped recipe to OUR model specs cannot: they read
the service's model specs, which are not published, and live with those specs instead.
"""

import os

import pytest

_LIMIT_PREFIXES = ("SANDBOX_", "REWARD_")


@pytest.fixture(autouse=True)
def _restore_limit_env():
    """Snapshot the limit env before each test and restore it exactly afterwards."""
    before = {k: v for k, v in os.environ.items() if k.startswith(_LIMIT_PREFIXES)}
    yield
    for key in [k for k in os.environ if k.startswith(_LIMIT_PREFIXES)]:
        if key not in before:
            del os.environ[key]
    os.environ.update(before)
