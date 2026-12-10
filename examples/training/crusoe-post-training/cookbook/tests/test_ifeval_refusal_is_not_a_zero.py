"""The IFEval grader's refusal must reach the caller, not arrive as a score of 0.

`ifeval.UnscoreableConstraint` exists because IFEval reward is `all(...)` over a row's
constraints: an id the registry cannot check, scored 0, makes the row permanently
unsatisfiable and the policy trains against a target it can never reach. The raise is the
guard. `scoring.batch.score_one` wraps every grader call in `except Exception -> ZERO`, and
used to re-raise only `ImportError` -- so the guard, a RuntimeError subclass, was
converted into precisely the silent zero it exists to prevent, on every affected row.

There was no behavioural test of the grader at all; the only ifeval test in this tree checks
that the optional extra declares what it imports. This covers the refusal path specifically.
"""
from __future__ import annotations

import pytest

from crusoe.post_training_cookbook.scoring.batch import ZERO, score_one
from crusoe.post_training_cookbook.scoring.ifeval import UnscoreableConstraint


def test_unscoreable_constraint_propagates_rather_than_scoring_zero():
    def grader(**_kw):
        raise UnscoreableConstraint("registry 'ifevalg' has no checker for {'bogus:id'}")

    with pytest.raises(UnscoreableConstraint):
        score_one(grader, "a response", "ground truth")


def test_import_error_still_propagates():
    """The clause this one sits beside, so a refactor cannot drop it silently."""
    def grader(**_kw):
        raise ImportError("no language detector")

    with pytest.raises(ImportError):
        score_one(grader, "a response", "ground truth")


def test_an_ordinary_grader_crash_is_still_a_zero_not_an_outage():
    """The other half of the contract: a crashed sandbox is a fact about ONE sample."""
    def grader(**_kw):
        raise ValueError("sandbox died on this row")

    assert score_one(grader, "a response", "ground truth") == dict(ZERO)


def test_a_normal_score_is_passed_through():
    def grader(**_kw):
        return {"score": 1.0, "solved": True}

    assert score_one(grader, "a response", "ground truth")["solved"] is True
