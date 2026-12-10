"""The timing metrics' NAMES and the decomposition the driver asserts. Not their definitions.

Definitions live in ONE place -- the timing-metrics reference, "Timing metrics" --
and a CPU test fails when a key below is missing from that table. Prose used to live here
too, in metrics.py and in the case files; the three copies disagreed within a week (the
retired wording was false on every eval step). Keep this module to names.
"""
from __future__ import annotations

import typing as T

#: Where the definitions are. The test asserts this section exists and names every key.
#: A repo-relative path would be wrong in half the places this package is read from:
#: it ships as a wheel beside notebooks as well as living in a source tree. Name the
#: document, not its location.
DEFINITIONS_HOME = "the timing-metrics reference (#timing-metrics)"

#: Foreground = the driver thread. Serial. These SUM to the step.
FOREGROUND: tuple[str, ...] = (
    "timing_s/step",
    "timing_s/step_blocked_on_rollout",
    "timing_s/step_kl_ref",
    "timing_s/step_train",
    "timing_s/step_eval",
    "timing_s/step_ckpt",
)
#: Background = the prescore thread. Concurrent with the step, NEVER added into it.
BACKGROUND: tuple[str, ...] = (
    "timing_s/rollout_generate",
    "timing_s/rollout_score",
)
#: Row flags and validity, not durations.
HEALTH: tuple[str, ...] = (
    "timing_s/is_drain",
    "health/reward_groups_zerofilled",
)
#: Deprecated names, still emitted for one release so existing dashboards keep working.
DEPRECATED: dict[str, str] = {
    "timing_s/reward_bg": "timing_s/rollout_generate + timing_s/rollout_score",
    "timing_s/gen": "timing_s/rollout_generate",
    "timing_s/train_sync": "timing_s/step_train",
    "timing_s/reward_wait": "timing_s/step_blocked_on_rollout",
}

#: step == sum(parts) within `tol`. The residual is next(data) + prompt rendering (~1.4%).
DECOMPOSITION: tuple[str, tuple[str, ...]] = (
    "timing_s/step",
    ("timing_s/step_blocked_on_rollout", "timing_s/step_kl_ref", "timing_s/step_train",
     "timing_s/step_eval", "timing_s/step_ckpt"),
)


def check_decomposition(row: T.Mapping[str, float], tol: float = 0.05) -> str | None:
    """Return an error string if step != sum(parts) within `tol`, else None. Partial rows skip."""
    total_key, parts = DECOMPOSITION
    if total_key not in row:
        return None
    present = [p for p in parts if p in row]
    if len(present) < 3:                      # blocked, kl_ref, train at minimum
        return None
    total = float(row[total_key])
    if total <= 0:
        return None
    got = sum(float(row[p]) for p in present)
    err = abs(got - total) / total
    if err <= tol:
        return None
    return (f"{total_key}={total:.2f} but "
            + " + ".join(f"{p.split('/')[-1]}={float(row[p]):.2f}" for p in present)
            + f" = {got:.2f} ({err:.1%} off, tolerance {tol:.0%}). The phase model no longer "
              f"closes: a phase is double-counted or unmeasured. Definitions: {DEFINITIONS_HOME}")


def describe() -> str:
    """The key list with the pointer -- for a log header."""
    return "\n".join(["FOREGROUND (sum to the step): " + ", ".join(FOREGROUND),
                      "BACKGROUND (concurrent; never added in): " + ", ".join(BACKGROUND),
                      "HEALTH: " + ", ".join(HEALTH),
                      f"definitions: {DEFINITIONS_HOME}"])
