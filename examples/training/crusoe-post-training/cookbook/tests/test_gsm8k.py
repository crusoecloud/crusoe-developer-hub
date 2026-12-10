"""The GSM8K lane: the loader's conversion contract and the grader's decisions.

No network — `load()` is the only part that needs one and the only part with no logic in it.
The build itself is exercised through `convert` plus the split rule, which is where every
decision that can be wrong actually lives.
"""

import json

import pytest

from crusoe.post_training_cookbook.datasets import schema
from crusoe.post_training_cookbook.datasets.sources import gsm8k as src
from crusoe.post_training_cookbook.scoring import compute_score
from crusoe.post_training_cookbook.scoring.gsm8k import equal, extract_answer, score_gsm8k

RECORD = {
    "question": "Natalia sold clips to 48 of her friends in April, and then she sold half "
                "as many clips in May. How many clips did Natalia sell altogether?",
    "answer": "In May she sold 48/2 = <<48/2=24>>24 clips.\n"
              "So she sold 48+24 = <<48+24=72>>72 clips altogether.\n#### 72",
}
LABEL = json.dumps({"final_answer": "72"})


# ── the loader ────────────────────────────────────────────────────────────────

class TestConvert:
    def test_the_row_passes_schema_validation(self):
        assert schema.validate_row(src.convert(RECORD)) == []

    def test_the_label_carries_only_the_final_answer(self):
        assert json.loads(src.convert(RECORD)["label"]) == {"final_answer": "72"}

    def test_the_prompt_asks_for_the_marker_the_grader_READS(self):
        """The corpus's own reference solutions end in `####` and the MODEL is asked for
        `\\boxed{}`. Two markers, two jobs — and the one in the prompt must be the one the
        reward extracts, or a correct answer scores 0. This is the test that pins them
        together across the two modules."""
        content = src.convert(RECORD)["input"][0]["content"]
        assert content.endswith(src.ANSWER_INSTRUCTION)
        assert extract_answer("working... " + src.ANSWER_INSTRUCTION.replace("{}", "{72}"))

    def test_there_is_no_system_turn(self):
        """schema.SYSTEM_PROMPT orders a Python code block — the opposite of this task."""
        assert [m["role"] for m in src.convert(RECORD)["input"]] == ["user"]

    def test_the_row_omits_the_difficulty_fields(self):
        """GSM8K ships no difficulty; padding "unknown" would sort as a real bucket and
        silently mis-weight iter_rows's difficulty sampling."""
        assert not set(schema.CODE_FIELDS) & set(src.convert(RECORD))

    def test_the_rationale_is_not_shipped(self):
        """Only the answer is graded. This is an RL corpus, not an SFT one."""
        assert "24 clips" not in json.dumps(src.convert(RECORD))

    @pytest.mark.parametrize("bad", [
        {"question": "", "answer": "#### 72"},
        {"question": "q", "answer": "no marker here"},
        {"question": "q", "answer": ""},
    ])
    def test_unusable_records_convert_to_none(self, bad):
        assert src.convert(bad) is None

    def test_a_thousands_separator_is_normalised_once_at_build_time(self):
        """Upstream writes `1,000`; a model writes `1000`. Both ends normalise at the same
        place so `equal` stays a comparison rather than a second parser."""
        assert src.final_answer("... so the total.\n#### 1,000") == "1000"

    def test_a_negative_answer_survives(self):
        assert src.final_answer("#### -5") == "-5"


class TestSplit:
    def test_the_split_follows_the_question_hash_not_the_position(self):
        """So a question lands on exactly one side regardless of upstream ordering."""
        questions = [f"how many apples does person {i} have?" for i in range(400)]
        val = {q for q in questions if src.in_val(q)}
        train = {q for q in questions if not src.in_val(q)}
        assert val and not (val & train)

    def test_mod_zero_disables_the_holdout(self):
        assert src.in_val("anything", mod=0) is False


class TestRegistration:
    def test_it_is_registered_and_names_a_card(self):
        import crusoe.post_training_cookbook.datasets as ds
        assert "gsm8k" in ds.available()
        assert ds.get("gsm8k").card == "crusoe/gsm8k.md"

    def test_the_upstream_revision_is_pinned(self):
        """The one source in this package that IS pinned — a rebuild reproduces the rows by
        construction, and the fingerprint then confirms the BUILD rather than detecting
        drift."""
        assert len(src.REVISION) == 40 and src.REVISION.isalnum()

    def test_the_build_is_fingerprinted(self):
        assert set(src.EXPECTED_MD5) == set(src.EXPECTED_BYTES) == {
            "gsm8k_train.jsonl", "gsm8k_val_indist.jsonl", "gsm8k_test.jsonl"}


# ── the grader ────────────────────────────────────────────────────────────────

class TestExtraction:
    def test_the_box_is_read(self):
        assert extract_answer("blah blah \\boxed{72}") == "72"

    def test_the_last_box_wins(self):
        """A model that restates the format instruction before answering boxes twice."""
        assert extract_answer("I will answer as \\boxed{0}.\nWorking...\n\\boxed{72}") == "72"

    def test_a_bolded_box_is_still_read(self):
        """Several checkpoints bold the final line unprompted; that is not a wrong answer."""
        assert extract_answer("**\\boxed{ **72** }**") == "72"

    def test_a_reasoning_trace_is_not_graded(self):
        """With thinking on the template OPENS the block, so the completion carries only the
        closing tag — and the trace is longer, so an un-stripped last-match would grade the
        draft. Measured as a capability collapse on IFBench for exactly this reason."""
        assert extract_answer("checking \\boxed{40} </think>\nThe answer is \\boxed{72}") == "72"

    def test_no_box_is_none_not_a_guess(self):
        """The alternative — take the last number anywhere — grades a different thing.
        Mixing the two across runs moves every number silently."""
        assert extract_answer("The answer is 72.") is None


class TestEquality:
    @pytest.mark.parametrize("predicted,target,expected", [
        ("72", "72", True),
        ("72.0", "72", True),        # a model writes the decimal, the reference does not
        ("1,000", "1000", True),
        ("$72", "72", True),
        ("72.", "72", True),
        ("71", "72", False),
        ("seventy-two", "72", False),
    ])
    def test_numeric_when_both_parse_string_otherwise(self, predicted, target, expected):
        assert equal(predicted, target) is expected


class TestScore:
    def test_a_correct_answer_scores_one_and_is_solved(self):
        r = score_gsm8k("working\n\\boxed{72}", LABEL)
        assert (r["score"], r["solved"], r["category"]) == (1.0, 1.0, "correct")

    def test_a_wrong_answer_is_zero_and_says_so(self):
        assert score_gsm8k("\\boxed{71}", LABEL)["category"] == "wrong"

    def test_a_missing_box_is_a_DIFFERENT_zero(self):
        """`no_answer` is usually truncation, `wrong` is arithmetic. They want different
        fixes, and a bare reward cannot tell them apart."""
        assert score_gsm8k("The answer is 72.", LABEL)["category"] == "no_answer"

    def test_there_is_no_partial_credit(self):
        """A near miss that looks like reasoning is still wrong; scoring it teaches the
        model to be plausible rather than correct."""
        assert score_gsm8k("\\boxed{72.0001}", LABEL)["score"] == 0.0

    def test_every_return_path_carries_the_same_keys(self):
        """A batched caller concatenates these dicts; a missing key crashes the concat."""
        shapes = {frozenset(score_gsm8k(resp, lab)) for resp, lab in (
            ("\\boxed{72}", LABEL), ("\\boxed{71}", LABEL), ("no box", LABEL),
            ("\\boxed{72}", "{not json"), ("\\boxed{72}", json.dumps({})))}
        assert len(shapes) == 1

    def test_an_unlabelled_row_is_refused_by_the_schema_and_scored_as_such(self):
        assert score_gsm8k("\\boxed{72}", json.dumps({}))["category"] == "no_target"
        assert schema.validate_row({"input": [{"role": "user", "content": "q"}],
                                    "label": json.dumps({"final_answer": " "}),
                                    "source": "gsm8k"})

    def test_zero_is_a_legitimate_answer_and_not_an_empty_label(self):
        """`if not value` would refuse it — the row is well formed and 0 is gradable."""
        assert schema.validate_row({"input": [{"role": "user", "content": "q"}],
                                    "label": json.dumps({"final_answer": "0"}),
                                    "source": "gsm8k"}) == []
        assert score_gsm8k("\\boxed{0}", json.dumps({"final_answer": "0"}))["score"] == 1.0


class TestDispatch:
    def test_the_adapter_routes_the_kind_to_this_grader(self):
        """And the failure mode when it does not: an unknown `reward.kind` falls through to
        the `code` scorer, which finds no test cases in a math label and scores every sample
        0 as `no_tests` — which reads as a model that cannot do arithmetic."""
        assert compute_score("gsm8k", "\\boxed{72}", LABEL)["score"] == 1.0
        assert compute_score("code", "\\boxed{72}", LABEL)["category"] == "no_tests"
