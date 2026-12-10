"""Verifiable grade-school math reward (GSM8K).

THE THIRD REWARD KIND, AND THE SIMPLEST. `code` runs a sandbox, `ifeval` runs constraint
checkers; this one compares one number. The whole task is: did the model land on the right
final answer. Reward is binary, and there is no partial credit — a chain of reasoning that
arrives at 71 instead of 72 is wrong, and scoring it 0.9 for looking right is exactly how a
math reward teaches a model to be plausible rather than correct.

STRICT EXTRACTION, DELIBERATELY. The answer is taken from the last `\\boxed{...}`, the marker
the row's own prompt asks for (`datasets/sources/gsm8k.py:ANSWER_INSTRUCTION`). The obvious
alternative — take the LAST NUMBER anywhere in the response — grades a DIFFERENT thing: a
response that reasons past its own conclusion ("...so 72. But if the price were 15...")
scores 1.0 under strict and 0.0 under last-number, and the reverse for a model that never
emits the marker. Mixing the two across runs would move every number with nothing signalling
it. A lenient arm is a new experiment with its own record, not a fallback.

NO CAS. GSM8K answers are integers or short decimals — the whole corpus is arithmetic — so
sympy buys nothing and would put a heavyweight import, and its own version-dependent
normalisation rules, on the reward path. Comparison is `Decimal` after `_normalise`, with a
string fallback.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation

#: `\boxed{72}`, tolerating the bolding and padding several checkpoints add unprompted.
_BOXED = re.compile(r"\\boxed\s*\{\s*\**\s*([^}]*?)\s*\**\s*\}")
_THINK_CLOSE = "</think>"


def strip_reasoning(text: str) -> str:
    """Drop a reasoning trace, so a scratchpad's discarded arithmetic cannot be graded.

    Same argument as `ifeval.strip_reasoning`, and the same shape of bug: with thinking on,
    the chat template OPENS the block, so the completion carries only the closing tag. A
    trace that boxes `40` before correcting itself would otherwise be scored on the draft,
    because extraction takes the LAST match and the trace is longer than the answer. No tag
    => unchanged, so this is a no-op on every thinking-off run.
    """
    i = text.rfind(_THINK_CLOSE)
    return text[i + len(_THINK_CLOSE):].lstrip() if i != -1 else text


def extract_answer(response: str) -> str | None:
    """The contents of the LAST `\\boxed{}`, or None if the model never emitted one.

    LAST, not first: a model that restates the format instruction before answering emits the
    marker twice, and the second one is the answer.
    """
    found = _BOXED.findall(strip_reasoning(response))
    return found[-1].strip() if found else None


def _normalise(value: str) -> str:
    """Thousands separators, currency and trailing punctuation off; nothing else touched."""
    return value.strip().replace(",", "").replace("$", "").rstrip(".").strip()


def equal(predicted: str, target: str) -> bool:
    """Numeric equality when both sides parse, exact string equality otherwise.

    Decimal, not float: `Decimal("72") == Decimal("72.0")` is True while the strings are not,
    and that IS the case the corpus produces (a model writes `72.0`, the reference says
    `72`). A value neither side can parse falls through to the string compare rather than
    raising — an unparseable answer is a wrong answer, not an outage.
    """
    p, t = _normalise(predicted), _normalise(target)
    try:
        return Decimal(p) == Decimal(t)
    except (InvalidOperation, ValueError):
        return p == t


def score_gsm8k(solution_str: str, ground_truth) -> dict:
    """Scorer for one sample. `ground_truth` is the row's label: {"final_answer"}.

    Every return path carries the SAME keys, for the reason adapter.py states: a batched
    caller concatenates these dicts and a missing key crashes the concat rather than the row.
    `category` separates the two ways a zero happens — `no_answer` (the model never emitted
    the marker, which is a FORMAT failure and usually means truncation) from `wrong` (it
    answered and was wrong). They want different fixes, and a bare reward cannot tell them
    apart.
    """
    try:
        gt = json.loads(ground_truth) if isinstance(ground_truth, str) else (ground_truth or {})
    except (json.JSONDecodeError, TypeError):
        return {"score": 0.0, "solved": 0.0, "category": "parse_error",
                "predicted": None, "target": None}

    target = gt.get("final_answer")
    if target is None:
        # An unscoreable ROW, not an unscoreable response — a build defect. `validate_row`
        # refuses it, so this is the belt to that braces.
        return {"score": 0.0, "solved": 0.0, "category": "no_target",
                "predicted": None, "target": None}

    predicted = extract_answer(solution_str)
    if predicted is None:
        return {"score": 0.0, "solved": 0.0, "category": "no_answer",
                "predicted": None, "target": target}

    ok = equal(predicted, str(target))
    return {"score": 1.0 if ok else 0.0, "solved": 1.0 if ok else 0.0,
            "category": "correct" if ok else "wrong",
            "predicted": predicted, "target": target}
