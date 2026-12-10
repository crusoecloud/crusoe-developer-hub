"""Verifiable instruction-following reward (IFEval / IFBench family).

TWO REGISTRIES, AND THEY MUST NOT BE CONFUSED. Training data
(`allenai/IF_multi_constraints_upto5`) is Tulu-3/IF-RLVR, generated against
open-instruct's **IFEvalG** registry; `allenai/IFBench_test` uses the **`ifbench`**
package's. Which one grades a row is carried in the row's own label, not inferred.

Measured on a 3,000-row training sample:

    IFEvalG  rows fully scoreable 3000/3000 (100.0%)   constraints covered 100.0%
    ifbench  rows fully scoreable  576/3000 ( 19.2%)   constraints covered  45.6%

The second line is the bug that made the first attempts produce nothing: the grader it
was pointed at scores an unknown id as `False`, and reward is `all(...)`, so four rows in
five were unsatisfiable by any output — silently. Reward stuck ~0.12, `grad_norm` exactly
0 on half the iterations. Hence the hard gate below: an unknown id RAISES rather than
scoring zero.

Training grades against IFEvalG alone (not a merge): it already covers 100% of rows, so
merging adds nothing and a merge would put ifbench checkers on the training path for no
benefit. Eval grades against `ifbench` alone. Verified: **0 of IFBench_test's 58 ids
appear in IFEvalG**, so the OOD measurement cannot be contaminated from the training side.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Sequence

#: ONE literal on ONE line, so the ImportError below is copy-pasteable. Wrapped across two
#: source strings it was not, and the test asserting the message caught that.
_IFBENCH_PIN = "git+https://github.com/allenai/IFBench@db69a6f05689830b0068b8f1529ebcfd2f3b164c"

_REGISTRIES: dict = {}
_LOCK = threading.Lock()


def _init_langdetect() -> None:
    """Load langdetect's profiles ONCE, single-threaded, and pin its seed.

    Two separate defects, both silent, both measured on a 64-thread pool with a cold
    factory: only 9 of 64 identical English sentences were detected as English.

    1. RACE. `langdetect.detect` lazily builds a module-level DetectorFactory on first
       call. Concurrent first calls interleave and lose, raising "Need to load profiles"
       and then "No features in text" — the checker catches LangDetectException and
       returns False, so a language constraint reads as *violated* rather than erroring.
       Our eval path scores on a 64-worker pool, so this fires in production, not in a
       single-threaded unit test.
    2. NONDETERMINISM. langdetect is randomised by default: the same response can score
       differently on two runs. A reward function must be a function.
    """
    from langdetect import detector_factory
    # init_factory() is itself `if _factory is None: build` — idempotent, but NOT atomic,
    # which is the race. Calling it here, under our lock, is what makes it safe.
    detector_factory.init_factory()
    detector_factory._factory.seed = 0


def _registry(name: str) -> dict:
    """Lazy, and locked: importing either registry drags nltk/langdetect, and workers that
    never score an IF row should not pay for it — but two threads must not race the
    import either."""
    if name not in _REGISTRIES:
        with _LOCK:
            if name not in _REGISTRIES:           # re-check under the lock
                if name == "ifevalg":
                    try:
                        from crusoe.post_training_cookbook.scoring.ifevalg.instructions_registry import (
                            INSTRUCTION_DICT as d,
                        )
                    except ImportError as e:      # the checkers' own deps, not ours
                        raise ImportError(
                            f"the vendored IFEvalG registry needs {e.name!r}, which is in "
                            "this package's `ifeval` extra: pip install "
                            "'crusoe-post-training-cookbook[ifeval]'. Refusing rather than scoring "
                            "0 -- a missing language detector would read as every language "
                            "constraint being VIOLATED.") from e
                elif name == "ifbench":
                    try:
                        from ifbench.instructions_registry import INSTRUCTION_DICT as d
                    except ImportError as e:
                        raise ImportError(
                            "the `ifbench` registry grades both eval sets and is NOT on "
                            "PyPI, so it cannot be a dependency of this wheel. Install it "
                            "pinned — the sha is part of the metric, because the registry "
                            "defines which constraints are checkable and an unpinned grader "
                            "changes the score silently:\n"
                            "  pip install 'ifbench @ " + _IFBENCH_PIN + "'") from e
                else:
                    raise ValueError(
                        f"unknown IF registry {name!r} (want 'ifevalg' or 'ifbench')")
                _init_langdetect()
                _REGISTRIES[name] = d
    return _REGISTRIES[name]


class UnscoreableConstraint(RuntimeError):
    """A constraint the selected registry cannot check. Refused, never scored zero."""


def unknown_ids(instruction_ids: Sequence[str], registry: str) -> list[str]:
    reg = _registry(registry)
    return [i for i in instruction_ids if i not in reg]


def verify(response: str, instruction_ids: Sequence[str], kwargs_list: Sequence[dict],
           prompt: str = "", registry: str = "ifevalg") -> tuple[float, bool, dict]:
    """(fraction satisfied, all satisfied, per-constraint-id outcomes).

    Mirrors the canonical IFEval loop, including the second `build_description(prompt=...)`
    for checkers that declare a `prompt` arg.
    """
    missing = unknown_ids(instruction_ids, registry)
    if missing:
        raise UnscoreableConstraint(f"registry {registry!r} has no checker for {missing}")

    reg = _registry(registry)
    results, per_id = [], {}
    # strict: a length mismatch silently DROPS trailing constraints, which under-scores a
    # row rather than failing it — the same silent-unsatisfiability class as an unknown id.
    # score_if pads kwargs to match, so this only fires on a caller bug.
    for iid, kw in zip(instruction_ids, kwargs_list, strict=True):
        checker = reg[iid](iid)
        clean = {k: v for k, v in (kw or {}).items() if v is not None}
        checker.build_description(**clean)
        args = checker.get_instruction_args()
        if args and "prompt" in args:
            checker.build_description(prompt=prompt)
        try:
            ok = bool(checker.check_following(response))
        except Exception:  # noqa: BLE001
            # A checker that throws on a given response is a genuine "not satisfied";
            # the unknown-id case is already refused above.
            ok = False
        results.append(ok)
        per_id[iid] = ok
    if not results:
        return 0.0, False, {}
    return sum(results) / len(results), all(results), per_id


_THINK_CLOSE = "</think>"


def strip_reasoning(text: str) -> str:
    """Drop a reasoning trace so constraints are checked against the ANSWER only.

    On a hybrid-reasoning model with thinking enabled, the chat template OPENS the
    reasoning block, so the completion starts inside the trace and carries only the
    closing tag — there is no `<think>` to match on. Scoring the whole completion then
    grades the model's scratchpad: measured on IFBench with Qwen3.8-27B, a
    `count:keywords_multiple` row fails because the trace enumerates every keyword while
    planning, and "no commas" / "all lowercase" / word-count rows fail for the same
    reason. It reads as a capability collapse (.367 -> .257) when it is a scoring bug.

    Split on the LAST close tag: a trace may legitimately contain the literal string.
    No tag (thinking disabled) => returns the text unchanged, so this is a no-op on
    every non-thinking eval.
    """
    i = text.rfind(_THINK_CLOSE)
    return text[i + len(_THINK_CLOSE):].lstrip() if i != -1 else text


#: Gemma-4's reasoning delimiters are special tokens, so a skip_special_tokens decode would erase them.
_SPECIAL_REASONING = ("<|channel>", "<channel|>")


def answer_text(tok, tokens) -> str:
    """Decode only the answer: tokens after the last reasoning close; an unclosed channel yields ""."""
    toks = list(tokens)
    to_id = getattr(tok, "convert_tokens_to_ids", None)
    o, c = (to_id(t) for t in _SPECIAL_REASONING) if to_id else (None, None)
    unk = getattr(tok, "unk_token_id", None)
    if isinstance(o, int) and isinstance(c, int) and unk not in (o, c):
        last_c = max((i for i, t in enumerate(toks) if t == c), default=-1)
        tail = toks[last_c + 1:]
        if o in tail:
            return ""
        toks = tail
    return tok.decode(toks, skip_special_tokens=True)


def score_if(solution_str: str, ground_truth) -> dict:
    """Scorer for one sample.

    `ground_truth` is the row's label: {"instruction_ids", "kwargs", "prompt", "registry"}.
    Reward is binary `all constraints satisfied` — the benchmark's own unit. `fraction` is
    reported but NOT used as reward: with group-relative advantages a dense partial score
    mostly reinforces satisfying whichever constraint in the set is easiest.
    """
    try:
        gt = json.loads(ground_truth) if isinstance(ground_truth, str) else (ground_truth or {})
    except (json.JSONDecodeError, TypeError):
        return {"score": 0.0, "solved": 0.0, "fraction": 0.0, "category": "parse_error",
                "n_constraints": 0, "per_id": {}}

    ids = list(gt.get("instruction_ids") or [])
    kws = list(gt.get("kwargs") or [{} for _ in ids])
    if len(kws) < len(ids):
        kws += [{}] * (len(ids) - len(kws))
    if not ids:
        return {"score": 0.0, "solved": 0.0, "fraction": 0.0, "category": "no_constraints",
                "n_constraints": 0, "per_id": {}}

    answer = strip_reasoning(solution_str)
    frac, ok, per_id = verify(answer, ids, kws, prompt=gt.get("prompt", ""),
                              registry=gt.get("registry", "ifevalg"))
    return {"score": 1.0 if ok else 0.0, "solved": 1.0 if ok else 0.0, "fraction": frac,
            "category": "ok", "n_constraints": len(ids), "per_id": per_id,
            "resp_chars": len(answer), "raw_chars": len(solution_str)}
