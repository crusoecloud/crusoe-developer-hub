import ast
import builtins
import inspect
import json
import random
import re

from . import sandbox

# Raise the fd soft limit to the hard limit at import. The local thread-pool path scores
# a whole batch concurrently from one process that is already holding the driver's HTTP
# connections; the sandbox's temp dir + 3 subprocess pipes per test then hit
# "OSError [Errno 24] Too many open files".
try:
    import resource as _resource
    _soft, _hard = _resource.getrlimit(_resource.RLIMIT_NOFILE)
    if _soft < _hard:
        _resource.setrlimit(_resource.RLIMIT_NOFILE, (_hard, _hard))
except Exception:  # noqa: BLE001 - never block reward import on a limits failure
    pass

_FENCE_PY = re.compile(r"```(?:python|py3?)[ \t]*\n(.*?)\n[ \t]*```", re.DOTALL)
_FENCE_ANY = re.compile(r"```[ \t]*\n(.*?)\n[ \t]*```", re.DOTALL)
_FENCE_OPEN = re.compile(r"```(?:python|py3?)?[ \t]*\n")


def extract_code(response: str) -> str:
    # strip thinking block first — prefer the final code after </think> over drafts inside it
    if "</think>" in response:
        response = response.split("</think>", 1)[-1]
    if m := _FENCE_PY.search(response):
        return m.group(1).strip()
    if m := _FENCE_ANY.search(response):
        return m.group(1).strip()
    # No closing fence — truncated mid-block. Take what follows the LAST opening marker, wherever
    # it is: "Here's the code:\n```python\nx = 1" used to come back prose-first and grade `fail`
    # instead of what it is, code that was cut off.
    opens = list(_FENCE_OPEN.finditer(response))
    if opens:
        return response[opens[-1].end():].strip()
    return response.strip()


def _decode_arg(v):
    """APPS stores fn_name args as JSON-encoded strings; decode them to Python values."""
    if isinstance(v, str):
        try:
            return json.loads(v)
        except (json.JSONDecodeError, ValueError):
            return v
    return v


def parse_test_cases(io: dict, max_cases: int = 10) -> list[dict]:
    # HumanEval: assert-based test harness — single test dict covering all asserts
    if "humaneval_test" in io:
        return [{"input": None, "expected": "PASS", "fn_name": None,
                 "humaneval_test": io["humaneval_test"],
                 "entry_point": io["entry_point"]}]

    inputs = io.get("inputs", [])
    outputs = io.get("outputs", [])
    fn_name = io.get("fn_name")
    if not inputs or not outputs:
        return []
    pairs = list(zip(inputs, outputs, strict=False))
    if len(pairs) > max_cases:
        # DETERMINISTIC subsample, seeded by the problem content. The process-global RNG
        # gave the N samples of one GRPO group N different test subsets, so group std
        # carried grader noise and no score was reproducible. hashlib, not hash():
        # reward shards are separate processes and PYTHONHASHSEED differs per worker.
        import hashlib
        seed = int(hashlib.md5(repr((inputs[0], outputs[0], len(pairs))).encode())
                   .hexdigest(), 16) & 0x7FFFFFFF
        pairs = random.Random(seed).sample(pairs, max_cases)
    tests = []
    for inp, out in pairs:
        if fn_name:
            # inp is a list of JSON-encoded argument strings
            fn_args = [_decode_arg(a) for a in (inp if isinstance(inp, list) else [inp])]
            expected = _decode_arg(out)
            # APPS stores fn_name outputs as JSON "[value]" — unwrap the outer list
            if isinstance(expected, list) and len(expected) == 1:
                expected = expected[0]
            # Skip malformed TACO test cases: matrix args that contain empty sub-lists
            # e.g. [[0,0],[0,1],[],[]] instead of [[0,0],[0,1]] — causes IndexError in model code
            def _has_empty_sublist(arg):
                return isinstance(arg, list) and any(isinstance(x, list) and len(x) == 0 for x in arg)
            if any(_has_empty_sublist(a) for a in fn_args):
                continue
            tests.append({"input": None, "expected": expected, "fn_name": fn_name, "fn_args": fn_args})
        else:
            # APPS stores some inputs/outputs as a list of lines — join them
            stdin = "\n".join(str(x) for x in inp) if isinstance(inp, list) else str(inp)
            expected = "\n".join(str(x) for x in out) if isinstance(out, list) else str(out)
            tests.append({"input": stdin, "expected": expected, "fn_name": None})
    return tests


def build_fn_harness(code: str, fn_name: str, fn_args: list) -> str:
    # The harness is a SEPARATE file that `import solution`s (sandbox.run(harness=...));
    # the model's code is never concatenated with grading logic. It used to be appended
    # to the model's file and print a random sentinel on success — but the model's code
    # runs first, so `print(re.findall(r"OK-...", open(__file__).read())[-1]); os._exit(0)`
    # scored 1.0 on every test. Now nothing in the child knows the answer: the harness
    # emits the RESULT as the last stdout line and eval_one compares it to `expected`
    # here. A solution that forges that line (or os._exit()s after printing a guess)
    # gains exactly what `return <guess>` would — it still has to know the answer.
    if "class Solution" in code:
        call = f"solution.Solution().{fn_name}(*{repr(fn_args)})"
    else:
        call = f"solution.{fn_name}(*{repr(fn_args)})"
    # Leading "\n": the solution may have left stdout mid-line. JSON, not repr: the parent
    # must decode without eval. Non-JSON results (sets, objects) go out as a repr under a
    # different key and can never equal the JSON-derived `expected`.
    return f"""import json
import sys
import solution
_result = {call}
try:
    _line = json.dumps({{"result": _result}})
except (TypeError, ValueError):
    _line = json.dumps({{"repr": repr(_result)}})
sys.stdout.write("\\n" + _line + "\\n")
"""


def _fn_result_matches(stdout: str, expected) -> bool:
    """Decode the harness's last stdout line and compare to the JSON-derived expected value.
    The JSON round trip makes tuples compare equal to lists (the old in-child `==` did not);
    sets/objects and >4300-digit ints (the parent keeps CPython's guard) never match."""
    lines = stdout.splitlines()
    if not lines:
        return False
    try:
        out = json.loads(lines[-1])
    except (json.JSONDecodeError, ValueError):
        return False
    return isinstance(out, dict) and "result" in out and out["result"] == expected


_GFG_LINE = re.compile(r"^(\w+)\s*=\s*(.+)$")


def _parse_gfg_stdin(stdin: str) -> dict | None:
    """Detect and parse GeeksForGeeks-style 'KEY = VALUE' stdin (one assignment per line)."""
    lines = [ln.strip() for ln in stdin.replace("\r\n", "\n").strip().splitlines() if ln.strip()]
    if not lines:
        return None
    result = {}
    for line in lines:
        m = _GFG_LINE.match(line)
        if not m:
            return None
        key, raw = m.group(1), m.group(2).strip()
        raw = raw.rstrip(",").strip()  # strip trailing comma (e.g. "N = 3,")
        if raw.startswith("{") and raw.endswith("}"):
            raw = "[" + raw[1:-1] + "]"  # curly-brace array: "{ 1, 3, 2}" → "[1, 3, 2]"
        try:
            result[key] = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            result[key] = raw  # keep as string (e.g. "2A", "FA")
    return result


def _run_gfg_harness(code: str, assignments: dict) -> tuple[str, int]:
    """Call the Solution method with GFG-parsed args; try json-inferred types then all-strings.
    Two-file like the other harnesses: the solution is imported, never concatenated."""
    methods = [m for m in re.findall(r"def (\w+)\s*\(self", code) if not m.startswith("__")]
    if not methods:
        return "", -1
    method = methods[0]

    def _harness(args_repr: str) -> tuple[str, int]:
        h = (f"import solution\n_result = solution.Solution().{method}({args_repr})\n"
             "print(_result)\n")
        return sandbox.run(code, stdin="", harness=h)

    # try 1: json-inferred types
    stdout, rc = _harness(", ".join(repr(v) for v in assignments.values()))
    if rc == 0:
        return stdout, rc

    # try 2: all values as strings
    stdout, rc = _harness(", ".join(repr(str(v)) for v in assignments.values()))
    return stdout, rc


def _compare(got: str, exp: str) -> bool:
    got, exp = got.strip(), exp.strip()
    if got == exp:
        return True
    # Integers compare EXACTLY. The float branch below graded 10**19+1 == 10**19+2 correct
    # (anything above 2**53 matched within ~2048) — factorials and 10**9+7 accumulations are
    # everywhere in APPS/TACO. `+10`/`1_0`: int() accepts them, so the tolerant spelling wins.
    try:
        return int(got) == int(exp)
    except ValueError:
        pass
    try:
        return abs(float(got) - float(exp)) < 1e-6
    except (ValueError, TypeError):
        pass
    # GFG: function returns a list → print gives "[1, 2, 3]", expected is "1, 2, 3"
    if got.startswith("[") and got.endswith("]"):
        try:
            got_items = json.loads(got)
            exp_items = [x.strip() for x in exp.split(",")]
            if len(got_items) == len(exp_items):
                return all(_compare(str(g), e) for g, e in zip(got_items, exp_items, strict=True))
        except Exception:
            pass
    return False


# ── HumanEval: the verdict is decided in the PARENT, like the other two paths ──────────
# HumanEval's `check(candidate)` is a function of asserts, so the old harness ran it in the
# child and signalled a pass with a per-run token. That verdict was forgeable without any
# token theft: `return _Always()` with `__eq__` -> True passed every problem, because the
# comparison itself ran in the model's interpreter. Now the child never sees the test code:
# `check` runs HERE, and `candidate` is a proxy that asks the child "what do you return for
# these args" over stdin/stdout. Replies are decoded into plain builtins before `==`, so
# the only way to satisfy an assert is to send the right value — which is the task.
#
# The codec is exact-TYPE, not isinstance: a subclass with its own __eq__ or __repr__ is
# "unsupported" and fails the check. Tuples/sets/dicts/bytes are tagged so they round-trip
# as themselves (an honest `(1, 2)` must still equal `(1, 2)`).

_SCALARS = (int, float, str, bool, type(None))


def _encode(v):
    t = type(v)
    if t in _SCALARS:
        return v
    if t is list:
        return [_encode(x) for x in v]
    if t is tuple:
        return {"__t": "tuple", "v": [_encode(x) for x in v]}
    if t in (set, frozenset):
        return {"__t": t.__name__, "v": [_encode(x) for x in v]}
    if t is dict:
        return {"__t": "dict", "v": [[_encode(k), _encode(x)] for k, x in v.items()]}
    if t is bytes:
        return {"__t": "bytes", "v": list(v)}
    return {"__t": "unsupported", "v": t.__name__}


def _decode(v):
    if type(v) is list:
        return [_decode(x) for x in v]
    if type(v) is dict:
        tag, inner = v.get("__t"), v.get("v")
        if tag == "tuple":
            return tuple(_decode(x) for x in inner)
        if tag in ("set", "frozenset"):
            return (set if tag == "set" else frozenset)(_decode(x) for x in inner)
        if tag == "dict":
            return {_decode(k): _decode(x) for k, x in inner}
        if tag == "bytes":
            return bytes(inner)
        raise ValueError(f"unsupported value from the candidate: {inner!r}")
    return v


def build_humaneval_harness(entry_point: str) -> str:
    # The child's whole job: answer `{"a": args, "k": kwargs}` lines with `{"ok", "v"}` lines.
    # It knows nothing about the test — not the asserts, not the expected values.
    # fd 0 is moved to a private handle and replaced with /dev/null BEFORE importing the
    # solution, so a module-level input() cannot eat a request; sys.stdout is pointed at
    # stderr (discarded) so a stray print() cannot corrupt the reply channel.
    codec = inspect.getsource(_encode) + "\n" + inspect.getsource(_decode)
    return f"""import json
import os
import sys

_SCALARS = (int, float, str, bool, type(None))

{codec}

def _main():
    requests = os.fdopen(os.dup(0), "r")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    replies = os.fdopen(os.dup(1), "w")
    sys.stdout = sys.stderr
    try:
        import solution
        fn = getattr(solution, {entry_point!r})
    except BaseException as e:  # noqa: BLE001
        replies.write(json.dumps({{"ok": False, "e": type(e).__name__}}) + "\\n")
        replies.flush()
        return
    for line in requests:
        req = json.loads(line)
        try:
            target = getattr(solution, req["f"]) if req.get("f") else fn
            result = target(*_decode(req["a"]), **_decode(req["k"]))
            reply = {{"ok": True, "v": _encode(result)}}
        except BaseException as e:  # noqa: BLE001
            reply = {{"ok": False, "e": type(e).__name__}}
        replies.write(json.dumps(reply) + "\\n")
        replies.flush()


_main()
"""


class _CandidateFailed(Exception):
    """The child died, timed out, raised, or replied with something that is not a value."""


def _prompt_helpers_used_by_check(test_code: str) -> set[str]:
    """Names `check` loads that neither it, the test module nor builtins define. Four HumanEval
    tests (32, 33, 38, 50) call helpers from the PROMPT (`poly`, `sort_third`, `encode_*`),
    which the old `from solution import *` harness picked up from the model's file. Those
    resolve to the child's copy — the one place the verdict still rests on model code, and
    inherent to how those problems are written (the model completes the file the helper is in).
    """
    tree = ast.parse(test_code)
    defined = set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
    check = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check"), None)
    if check is None:
        return set()
    return {n.id for n in ast.walk(check)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined}


def _ask(sess, request: dict):
    reply = sess.ask(json.dumps(request))
    if reply is None:
        raise _CandidateFailed("no reply")
    try:
        msg = json.loads(reply)
    except (json.JSONDecodeError, ValueError) as e:
        raise _CandidateFailed("garbage on the reply channel") from e
    if not (type(msg) is dict and msg.get("ok") is True):
        raise _CandidateFailed(str(msg)[:200])
    return _decode(msg.get("v"))


def eval_humaneval(code: str, test_code: str, entry_point: str) -> bool:
    ns: dict = {}
    try:
        exec(test_code, ns)  # the dataset's check() + its imports/helpers; trusted ground truth
    except Exception:  # noqa: BLE001
        return False
    check = ns.get("check")
    if not callable(check):
        return False
    with sandbox.Session(code, build_humaneval_harness(entry_point)) as sess:
        def remote(name: str | None):
            def call(*args, **kwargs):
                return _ask(sess, {"f": name, "a": _encode(list(args)), "k": _encode(kwargs)})
            return call

        candidate = remote(None)
        for helper in _prompt_helpers_used_by_check(test_code):
            ns.setdefault(helper, remote(helper))
        try:
            check(candidate)
            return True
        except Exception:  # noqa: BLE001 - AssertionError, _CandidateFailed, anything the check raises
            return False


def eval_one(code: str, test: dict) -> bool:
    if test.get("humaneval_test"):
        return eval_humaneval(code, test["humaneval_test"], test["entry_point"])
    if test["fn_name"]:
        harness = build_fn_harness(code, test["fn_name"], test["fn_args"])
        stdout, rc = sandbox.run(code, stdin="", harness=harness)
        return rc == 0 and _fn_result_matches(stdout, test["expected"])
    else:
        exp = str(test["expected"])
        stdout, rc = sandbox.run(code, stdin=test["input"])
        if rc == 0 and _compare(stdout, exp):
            return True

        # GFG fallback: stdin is 'KEY = VALUE' lines and code defines class Solution
        # (covers cases where the class produces no stdout or the stdin format is wrong)
        if "class Solution" in code:
            gfg = _parse_gfg_stdin(test["input"])
            if gfg:
                stdout, rc = _run_gfg_harness(code, gfg)
                if rc == 0:
                    return _compare(stdout, exp)
        return False

