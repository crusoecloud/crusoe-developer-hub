#!/usr/bin/env python3
"""Unit tests for crusoe.post_training_cookbook.datasets: loading, converting, normalising, splitting, checking.

    python -m unittest testing.test_crusoe_mill_cookbook.datasets -v     # from the repo root
    python testing/test_crusoe_mill_cookbook.datasets.py

No network, no /models, no GPU: every test builds its own fixtures, so this runs anywhere
in well under a second. `load()` is the only part of a dataset that needs the outside
world, and it is deliberately the only part with no logic in it — everything worth testing
(convert, normalize, split, verify) is pure.

The heaviest thing in here is the BYTE CONTRACT test: builds are fingerprinted by md5, so
a serialisation change that alters no problem at all still invalidates every recorded
fingerprint. test_row_is_byte_identical pins the exact output line.
"""

import base64
import hashlib
import json
import os
import pickle
import sys
import tempfile
import unittest
import unittest.mock
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import crusoe.post_training_cookbook.datasets as ds  # noqa: E402
from crusoe.post_training_cookbook.datasets import core  # noqa: E402
from crusoe.post_training_cookbook.datasets.sources import (  # noqa: E402
    apps_taco,
    guess_number,
    humaneval,
    lcb_v6,
)

# ── fixtures ───────────────────────────────────────────────────────────────────

def encode_private(tests):
    """Reproduce LCB's private-test encoding: base64 <- zlib <- pickle <- JSON string."""
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode("utf-8")


STDIN_REC = {
    "question_id": "cf-1234A",
    "question_content": "Read two integers and print their sum.",
    "starter_code": "",
    "difficulty": "easy",
    "platform": "codeforces",
    "contest_date": "2024-06-01T00:00:00",
    "public_test_cases": json.dumps([{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]),
    "private_test_cases": encode_private([
        {"input": "4 5\n", "output": "9\n", "testtype": "stdin"},
        {"input": "1 2\n", "output": "3\n", "testtype": "stdin"},   # duplicate of the public one
    ]),
}

FUNC_REC = {
    "question_id": "lc-42",
    "question_content": "Return the sum of a and b.",
    "starter_code": "class Solution:\n    def twoSum(self, a: int, b: int) -> int:\n",
    "difficulty": "medium",
    "platform": "leetcode",
    "contest_date": "2025-03-01T00:00:00",
    "public_test_cases": json.dumps([{"input": "1\n2", "output": "3", "testtype": "functional"}]),
    "private_test_cases": encode_private([
        {"input": "3\n4", "output": "7", "testtype": "functional"}]),
}


def label(inputs, outputs, fn_name=None):
    io = {"inputs": inputs, "outputs": outputs}
    if fn_name:
        io["fn_name"] = fn_name
    return json.dumps(io)


def write_rows(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read(path, mode="r"):
    with open(path, mode) as f:
        return f.read()


# ── load ───────────────────────────────────────────────────────────────────────

class SplitTrailingNewline(unittest.TestCase):
    """`split_by_difficulty` must accept a corpus whose final line has no trailing newline.

    It used to refuse one: the writer normalises the missing newline into every part, while
    the round-trip proof compared against the un-normalised source, so the parts came back one
    byte longer and the build died with "split does not re-merge to the source" — a
    data-corruption message for a missing byte. `append_jsonl` in the same module already
    repairs that exact input shape, so the two halves disagreed about whether it was legal.
    """

    def _corpus(self, tmp, tail):
        src = os.path.join(tmp, "s.jsonl")
        rows = [{"difficulty": b, "t": "naive cafe " + b} for b in ("easy", "mid", "hard")]
        with open(src, "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + tail)
        return src

    def test_a_corpus_without_a_final_newline_still_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._corpus(tmp, "")
            _, counts = core.split_by_difficulty(src, tmp, "p", log=lambda *_: None)
            self.assertEqual(counts, {"easy": 1, "mid": 1, "hard": 1})

    def test_a_corpus_with_a_final_newline_still_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._corpus(tmp, "\n")
            _, counts = core.split_by_difficulty(src, tmp, "p", log=lambda *_: None)
            self.assertEqual(counts, {"easy": 1, "mid": 1, "hard": 1})

    def test_the_round_trip_proof_still_refuses_a_dropped_row(self):
        """Accepting the newline case must not blunt the proof it lives inside.

        Sabotage the writer so one row never reaches its part file. The parts then no longer
        concatenate back to the source, and the build must refuse — for both source shapes.
        """
        for tail in ("", "\n"):
            with tempfile.TemporaryDirectory() as tmp:
                src = self._corpus(tmp, tail)
                real_open = core.open if hasattr(core, "open") else open

                class DroppingHandle:
                    def __init__(self, fh):
                        self._fh, self._seen = fh, 0

                    def write(self, data):
                        self._seen += 1
                        if self._seen == 1:          # swallow this bucket's first row
                            return len(data)
                        return self._fh.write(data)

                    def __getattr__(self, name):
                        return getattr(self._fh, name)

                def fake_open(path, mode="r", *a, _open=real_open, **k):
                    fh = _open(path, mode, *a, **k)
                    if "w" in mode and "p_mid" in str(path):
                        fh = DroppingHandle(fh)
                    return fh

                with unittest.mock.patch.object(core, "open", fake_open, create=True):
                    with self.assertRaises(core.DatasetError) as ctx:
                        core.split_by_difficulty(src, tmp, "p", log=lambda *_: None)
                self.assertIn("do not reproduce the source bytes", str(ctx.exception))

class TestLoad(unittest.TestCase):
    def test_decode_private_round_trip(self):
        tests = [{"input": "a\n", "output": "b\n", "testtype": "stdin"}]
        self.assertEqual(lcb_v6.decode_private(encode_private(tests)), tests)

    def test_collect_tests_dedups_public_and_private_preserving_order(self):
        tests = lcb_v6.collect_tests(STDIN_REC)
        self.assertEqual([t["input"] for t in tests], ["1 2\n", "4 5\n"])

    def test_collect_tests_survives_corrupt_private_blob(self):
        rec = dict(STDIN_REC, private_test_cases="not-base64-at-all")
        self.assertEqual([t["input"] for t in lcb_v6.collect_tests(rec)], ["1 2\n"])


# ── convert ────────────────────────────────────────────────────────────────────

class TestConvertLcb(unittest.TestCase):
    def test_stdin_problem(self):
        row = ds.convert("lcb_v6", STDIN_REC)
        io = json.loads(row["label"])
        self.assertEqual(io["inputs"], ["1 2\n", "4 5\n"])
        self.assertEqual(io["outputs"], ["3\n", "9\n"])
        self.assertNotIn("fn_name", io)          # stdin problems must not carry one
        self.assertEqual(row["source"], "lcb_v6")
        self.assertEqual(row["difficulty"], "easy")
        self.assertEqual(row["difficulty_level"], 0)
        self.assertEqual(row["input"][0]["role"], "system")
        self.assertEqual(row["input"][1]["content"], STDIN_REC["question_content"])

    def test_functional_problem(self):
        row = ds.convert("lcb_v6", FUNC_REC)
        io = json.loads(row["label"])
        self.assertEqual(io["fn_name"], "twoSum")
        self.assertEqual(io["inputs"], [["1", "2"], ["3", "4"]])   # one JSON arg per line
        self.assertEqual(io["outputs"], ["[3]", "[7]"])            # wrapped for the len-1 unwrap
        self.assertEqual(row["difficulty"], "mid")
        self.assertIn("Complete the following starter code:", row["input"][1]["content"])

    def test_unknown_difficulty_falls_into_its_own_bucket(self):
        row = ds.convert("lcb_v6", dict(STDIN_REC, difficulty="impossible"))
        self.assertEqual(row["difficulty"], "unknown")
        self.assertEqual(row["difficulty_level"], -1)
        self.assertEqual(row["difficulty_raw"], "impossible")

    def test_unusable_problems_convert_to_none(self):
        no_tests = dict(STDIN_REC, public_test_cases="[]", private_test_cases="")
        self.assertIsNone(ds.convert("lcb_v6", no_tests))

        # starter_code we cannot read a method name out of
        bad_starter = dict(FUNC_REC, starter_code="class Solution:\n    pass\n")
        self.assertIsNone(ds.convert("lcb_v6", bad_starter))

        # functional problem whose tests are all stdin-typed
        wrong_type = dict(FUNC_REC,
                          public_test_cases=json.dumps(
                              [{"input": "1\n2", "output": "3", "testtype": "stdin"}]),
                          private_test_cases="")
        self.assertIsNone(ds.convert("lcb_v6", wrong_type))

    def test_wrap_output_survives_the_len1_unwrap_for_every_type(self):
        """reward.py json-decodes the output and unwraps a length-1 list. Round-trip it."""
        for original in (3, "hello", True, None, [1, 2, 3], {"k": "v"}, [7]):
            wrapped = lcb_v6.wrap_output(json.dumps(original))
            decoded = json.loads(wrapped)
            self.assertIsInstance(decoded, list)
            self.assertEqual(len(decoded), 1)
            self.assertEqual(decoded[0], original)

    def test_wrap_output_keeps_non_json_text_as_a_string(self):
        self.assertEqual(json.loads(lcb_v6.wrap_output("YES\n"))[0], "YES\n")

    def test_converted_rows_pass_schema_validation(self):
        for rec in (STDIN_REC, FUNC_REC):
            self.assertEqual(ds.validate_row(ds.convert("lcb_v6", rec)), [])

    def test_row_is_byte_identical(self):
        """BYTE CONTRACT. Builds are fingerprinted by md5, so the exact serialisation of a
        row is part of the dataset's identity — key order, ensure_ascii=False, separators.
        This literal was captured from the pre-refactor lcb_v6_prep.py; if a change makes
        it fail, the recorded EXPECTED_MD5 values are no longer valid either."""
        row = ds.convert("lcb_v6", STDIN_REC)
        self.assertEqual(
            json.dumps(row, ensure_ascii=False),
            '{"input": [{"role": "system", "content": "You are an expert competitive programmer. '
            'OUTPUT RULES — follow exactly:\\n- Your ENTIRE response must be one Python code '
            'block.\\n- Wrap it in ```python ... ``` fences.\\n- Write NO explanations, NO '
            'reasoning, NO prose — only code inside the fence.\\n- The code must read from stdin '
            'and write to stdout (unless a function signature is given, in which case complete '
            'it)."}, {"role": "user", "content": "Read two integers and print their sum."}], '
            '"label": "{\\"inputs\\": [\\"1 2\\\\n\\", \\"4 5\\\\n\\"], \\"outputs\\": '
            '[\\"3\\\\n\\", \\"9\\\\n\\"]}", "source": "lcb_v6", "difficulty": "easy", '
            '"difficulty_raw": "easy", "difficulty_level": 0, "lcb_question_id": "cf-1234A", '
            '"platform": "codeforces", "contest_date": "2024-06-01T00:00:00"}')


class TestConvertAppsTaco(unittest.TestCase):
    APPS_REC = {"question": "Print hello.", "starter_code": "",
                "difficulty": "interview",
                "input_output": json.dumps({"inputs": ["a\n"], "outputs": ["b\n"]})}

    def test_apps_row(self):
        row = ds.convert("apps", self.APPS_REC)
        self.assertEqual(row["source"], "apps")
        self.assertEqual(row["difficulty"], "mid")
        self.assertEqual(row["difficulty_raw"], "interview")
        self.assertEqual(ds.validate_row(row), [])

    def test_taco_difficulty_recalibration(self):
        row = ds.convert("taco", dict(self.APPS_REC, difficulty="MEDIUM_HARD"))
        self.assertEqual(row["difficulty"], "mid")     # mid, not lumped in with VERY_HARD
        row = ds.convert("taco", dict(self.APPS_REC, difficulty="UNKNOWN_DIFFICULTY"))
        self.assertEqual(row["difficulty"], "unknown")  # own bucket, not silently dropped

    def test_problems_without_tests_convert_to_none(self):
        for empty in ("", "{}", None):
            self.assertIsNone(ds.convert("apps", dict(self.APPS_REC, input_output=empty)))

    def test_every_dataset_emits_the_same_base_schema(self):
        """The property that lets reward.py stay dataset-agnostic."""
        rows = [ds.convert("lcb_v6", STDIN_REC),
                ds.convert("apps", self.APPS_REC),
                ds.convert("taco", self.APPS_REC)]
        for row in rows:
            self.assertEqual(list(row)[:6], ["input", "label", "source", "difficulty",
                                             "difficulty_raw", "difficulty_level"])
            self.assertEqual(ds.validate_row(row), [])
        # identical system prompt across datasets
        self.assertEqual({r["input"][0]["content"] for r in rows}, {ds.SYSTEM_PROMPT})


# ── normalize ──────────────────────────────────────────────────────────────────

class TestNormalizeLabel(unittest.TestCase):
    def test_keeps_everything_under_the_ceiling(self):
        lbl = label(["a" * 10, "b" * 20], ["x", "y"])
        out, before, after = ds.normalize(lbl, 100)
        self.assertEqual((before, after), (2, 2))
        self.assertEqual(json.loads(out)["inputs"], ["a" * 10, "b" * 20])

    def test_drops_oversize_tests_and_preserves_upstream_order(self):
        lbl = label(["a" * 10, "B" * 500, "c" * 10, "D" * 500, "e" * 10], ["1", "2", "3", "4", "5"])
        out, before, after = ds.normalize(lbl, 100)
        io = json.loads(out)
        self.assertEqual((before, after), (5, 3))
        self.assertEqual(io["inputs"], ["a" * 10, "c" * 10, "e" * 10])
        self.assertEqual(io["outputs"], ["1", "3", "5"])      # inputs and outputs stay paired

    def test_an_oversize_output_drops_the_pair_too(self):
        out, _, after = ds.normalize(label(["small"], ["X" * 500]), 100)
        self.assertEqual(after, 1)                            # nothing survived -> smallest kept
        self.assertEqual(json.loads(out)["inputs"], ["small"])

    def test_keeps_the_smallest_test_when_everything_is_oversize(self):
        """A problem with no tests is silently unscoreable — strictly worse than one big test."""
        lbl = label(["a" * 900, "b" * 200, "c" * 500], ["1", "2", "3"])
        out, before, after = ds.normalize(lbl, 100)
        io = json.loads(out)
        self.assertEqual((before, after), (3, 1))
        self.assertEqual(io["inputs"], ["b" * 200])
        self.assertEqual(io["outputs"], ["2"])

    def test_returns_none_only_when_there_were_no_tests_at_all(self):
        out, before, after = ds.normalize(label([], []), 100)
        self.assertIsNone(out)
        self.assertEqual((before, after), (0, 0))

    def test_preserves_fn_name(self):
        out, _, _ = ds.normalize(label([["1", "2"]], ["[3]"], fn_name="twoSum"), 100)
        io = json.loads(out)
        self.assertEqual(io["fn_name"], "twoSum")
        self.assertEqual(list(io), ["inputs", "outputs", "fn_name"])   # byte contract

    def test_sizes_non_string_inputs_by_their_json_length(self):
        """Functional args are lists, not strings — len() would measure the wrong thing."""
        big = [["x" * 200], ["y"]]
        out, before, after = ds.normalize(label(big, ["[1]", "[2]"], fn_name="f"), 100)
        self.assertEqual((before, after), (2, 1))
        self.assertEqual(json.loads(out)["inputs"], [["y"]])


class TestNormalizeFile(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def _run(self, rows, ceiling=100):
        src, dst = os.path.join(self.dir, "src.jsonl"), os.path.join(self.dir, "dst.jsonl")
        write_rows(src, rows)
        st = core.normalize_file(src, dst, ceiling, id_field="qid", log=core.quiet)
        return st, [json.loads(ln) for ln in read(dst).splitlines()]

    def test_counts_and_retention(self):
        rows = [{"qid": "a", "difficulty": "easy", "label": label(["x", "Y" * 500], ["1", "2"])},
                {"qid": "b", "difficulty": "mid", "label": label(["z"], ["3"])}]
        st, out = self._run(rows)
        self.assertEqual((st.problems_in, st.problems_out), (2, 2))
        self.assertEqual((st.tests_in, st.tests_out), (3, 2))
        self.assertAlmostEqual(st.test_retention, 2 / 3)

    def test_non_label_fields_are_carried_through_untouched(self):
        rows = [{"qid": "a", "difficulty": "hard", "platform": "atcoder",
                 "label": label(["x"], ["1"])}]
        _, out = self._run(rows)
        self.assertEqual(out[0]["platform"], "atcoder")
        self.assertEqual(out[0]["difficulty"], "hard")

    def test_a_problem_with_no_tests_fails_the_build(self):
        """Shipping a short split silently is worse than failing loudly."""
        rows = [{"qid": "empty", "label": label([], [])}]
        with self.assertRaises(core.DatasetError) as cm:
            self._run(rows)
        self.assertIn("empty", str(cm.exception))


# ── split ──────────────────────────────────────────────────────────────────────

class TestSplitByDifficulty(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.src = os.path.join(self.dir, "val_full.jsonl")

    def test_partitions_and_re_merges_byte_for_byte(self):
        rows = [{"difficulty": d, "label": label([f"in{i}"], [f"out{i}"]), "n": i}
                for i, d in enumerate(["easy", "hard", "mid", "hard", "easy", "hard"])]
        write_rows(self.src, rows)
        paths, counts = core.split_by_difficulty(self.src, self.dir, "val", log=core.quiet)
        self.assertEqual(counts, {"easy": 2, "mid": 1, "hard": 3})
        self.assertEqual(sum(counts.values()), len(rows))
        # the round-trip md5 proof runs inside split_by_difficulty; assert the parts too
        merged = sum((read(p).splitlines() for p in paths.values()), [])
        self.assertEqual(sorted(merged), sorted(read(self.src).splitlines()))

    def test_lines_are_copied_verbatim_not_re_serialised(self):
        """A json round-trip would reorder keys or renormalise escapes, and then the splits
        would no longer concatenate back to val_full."""
        raw = '{"difficulty": "easy", "z": 1, "a": 2, "s": "caf\\u00e9"}\n'
        with open(self.src, "w") as f:
            f.write(raw)
        paths, _ = core.split_by_difficulty(self.src, self.dir, "val", log=core.quiet)
        self.assertEqual(read(paths["easy"]), raw)

    def test_an_unexpected_bucket_is_fatal(self):
        write_rows(self.src, [{"difficulty": "easy"}, {"difficulty": "impossible"}])
        with self.assertRaises(core.DatasetError) as cm:
            core.split_by_difficulty(self.src, self.dir, "val", log=core.quiet)
        self.assertIn("impossible", str(cm.exception))

    def test_reports_the_offending_line_number(self):
        write_rows(self.src, [{"difficulty": "easy"}, {"difficulty": "mid"},
                              {"difficulty": None}])
        with self.assertRaises(core.DatasetError) as cm:
            core.split_by_difficulty(self.src, self.dir, "val", log=core.quiet)
        self.assertIn("line 3", str(cm.exception))


class TestAppendVerbatim(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.a = os.path.join(self.dir, "a.jsonl")
        self.b = os.path.join(self.dir, "b.jsonl")

    def test_appends_bytes_unchanged(self):
        with open(self.a, "w") as f:
            f.write('{"i": 1}\n')
        with open(self.b, "w") as f:
            f.write('{"z": 2, "a": 3, "s": "caf\\u00e9"}\n')
        n = core.append_verbatim(self.a, self.b)
        self.assertEqual(read(self.a), '{"i": 1}\n{"z": 2, "a": 3, "s": "caf\\u00e9"}\n')
        self.assertEqual(n, os.path.getsize(self.b))

    def test_inserts_a_newline_rather_than_fusing_two_rows(self):
        """Without this, the last row of A and the first of B become one unparseable line."""
        with open(self.a, "w") as f:
            f.write('{"i": 1}')            # no trailing newline
        with open(self.b, "w") as f:
            f.write('{"i": 2}\n')
        core.append_verbatim(self.a, self.b)
        self.assertEqual([json.loads(ln) for ln in read(self.a).splitlines()],
                         [{"i": 1}, {"i": 2}])

    def test_appending_to_a_missing_destination_creates_it(self):
        with open(self.b, "w") as f:
            f.write('{"i": 2}\n')
        core.append_verbatim(self.a, self.b)
        self.assertEqual(read(self.a), '{"i": 2}\n')


class TestEvalAllBuild(unittest.TestCase):
    """The full-release eval file: whole release, every test, base-checkpoint only."""

    RECS = [
        dict(STDIN_REC, question_id="t0", difficulty="easy",
             contest_date="2024-05-01T00:00:00"),
        dict(FUNC_REC, question_id="t1", difficulty="medium",
             contest_date="2024-07-01T00:00:00"),
        dict(STDIN_REC, question_id="v0", difficulty="hard",
             contest_date="2025-02-01T00:00:00"),
        dict(FUNC_REC, question_id="v1", difficulty="easy",
             contest_date="2025-03-01T00:00:00"),
    ]

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self._real_load = lcb_v6.load
        lcb_v6.load = lambda *a, **k: self.RECS

    def tearDown(self):
        lcb_v6.load = self._real_load

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_not_written_by_default(self):
        lcb_v6.build(self.dir, log=core.quiet)
        self.assertFalse(os.path.exists(self.path("lcb_v6_all_full.jsonl")))

    def test_covers_the_whole_release(self):
        lcb_v6.build(self.dir, log=core.quiet, eval_all=True)
        allf = [json.loads(ln) for ln in read(self.path("lcb_v6_all_full.jsonl")).splitlines()]
        self.assertEqual([r["lcb_question_id"] for r in allf], ["t0", "t1", "v0", "v1"])
        self.assertEqual(len(allf), len(self.RECS))

    def test_val_half_is_byte_identical_to_val_full(self):
        """The property that makes the two files agree by construction, not by luck."""
        lcb_v6.build(self.dir, log=core.quiet, eval_all=True)
        val_full = read(self.path("lcb_v6_val_full.jsonl"))
        self.assertTrue(read(self.path("lcb_v6_all_full.jsonl")).endswith(val_full))

    def test_uses_the_val_ceiling_not_trains(self):
        """Comparability needs every test; the 100 KB train ceiling would drop some."""
        big = dict(STDIN_REC, question_id="big", difficulty="easy",
                   contest_date="2024-01-01T00:00:00",
                   public_test_cases=json.dumps([
                       {"input": "x" * 150_000, "output": "1\n", "testtype": "stdin"},
                       {"input": "small", "output": "2\n", "testtype": "stdin"}]),
                   private_test_cases="")
        lcb_v6.load = lambda *a, **k: [big] + self.RECS
        lcb_v6.build(self.dir, log=core.quiet, eval_all=True)

        def tests_for(fname, qid):
            for row in ds.read_jsonl(self.path(fname)):
                if row["lcb_question_id"] == qid:
                    return json.loads(row["label"])["inputs"]
            return None

        self.assertEqual(len(tests_for("lcb_v6_all_full.jsonl", "big")), 2)   # kept
        self.assertEqual(len(tests_for("lcb_v6_train_trim.jsonl", "big")), 1)  # trimmed

    def test_refuses_to_run_without_a_normal_build(self):
        with self.assertRaises(core.DatasetError) as cm:
            lcb_v6.build_eval_all(self.dir, log=core.quiet)
        self.assertIn("run the normal build first", str(cm.exception))

    def test_is_deterministic(self):
        lcb_v6.build(self.dir, log=core.quiet, eval_all=True)
        first = core.md5_file(self.path("lcb_v6_all_full.jsonl"))
        second_dir = tempfile.mkdtemp()
        lcb_v6.build(second_dir, log=core.quiet, eval_all=True)
        self.assertEqual(core.md5_file(os.path.join(second_dir, "lcb_v6_all_full.jsonl")), first)


# ── check ──────────────────────────────────────────────────────────────────────

class TestVerify(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "a.jsonl")
        with open(self.path, "w") as f:
            f.write('{"x": 1}\n')
        self.size = os.path.getsize(self.path)
        self.md5 = hashlib.md5(read(self.path, "rb")).hexdigest()

    def test_matching_build_passes(self):
        r = core.verify(self.dir, {"a.jsonl": self.size}, {"a.jsonl": self.md5})
        self.assertTrue(r.ok)
        self.assertIn("CHECK PASSED", r.report())

    def test_size_mismatch_fails(self):
        r = core.verify(self.dir, {"a.jsonl": self.size + 1}, {})
        self.assertFalse(r.ok)
        self.assertIn("FAIL", r.report())

    def test_md5_mismatch_fails_even_when_the_size_matches(self):
        """The case a size check alone cannot catch: same bytes count, different content."""
        r = core.verify(self.dir, {"a.jsonl": self.size}, {"a.jsonl": "0" * 32})
        self.assertFalse(r.ok)

    def test_missing_file_fails(self):
        r = core.verify(self.dir, {"gone.jsonl": 1}, {})
        self.assertFalse(r.ok)
        self.assertIn("MISSING", r.report())

    def test_no_baseline_is_not_a_pass(self):
        r = core.verify(self.dir, {}, {})
        self.assertFalse(r.ok)
        self.assertIn("no baseline recorded", r.report())

    def test_an_absent_optional_file_is_not_a_failure(self):
        """A default build has no --eval-all artefact; check must not fail over it."""
        r = core.verify(self.dir, {"a.jsonl": self.size}, {"a.jsonl": self.md5},
                        optional_bytes={"opt.jsonl": 99}, optional_md5={"opt.jsonl": "0" * 32})
        self.assertTrue(r.ok)

    def test_a_present_optional_file_is_still_checked(self):
        """...but if you did build it, it gets the same guarantee as everything else."""
        opt = os.path.join(self.dir, "opt.jsonl")
        with open(opt, "w") as f:
            f.write('{"y": 2}\n')
        good = core.verify(self.dir, {"a.jsonl": self.size}, {},
                           optional_bytes={"opt.jsonl": os.path.getsize(opt)},
                           optional_md5={"opt.jsonl": core.md5_file(opt)})
        self.assertTrue(good.ok)
        bad = core.verify(self.dir, {"a.jsonl": self.size}, {},
                          optional_bytes={"opt.jsonl": os.path.getsize(opt)},
                          optional_md5={"opt.jsonl": "0" * 32})
        self.assertFalse(bad.ok)

    def test_lcb_records_an_eval_all_fingerprint(self):
        spec = ds.get("lcb_v6")
        self.assertEqual(set(spec.optional_md5), {"lcb_v6_all_full.jsonl"})
        self.assertEqual(set(spec.optional_bytes), set(spec.optional_md5))
        # the opt-in file must not be in the required set, or default builds break
        self.assertNotIn("lcb_v6_all_full.jsonl", spec.expected_bytes)


# ── manifest + stats ───────────────────────────────────────────────────────────

class TestManifestAndStats(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "val.jsonl")
        write_rows(self.path, [
            ds.convert("lcb_v6", STDIN_REC),
            ds.convert("lcb_v6", FUNC_REC),
        ])

    def test_manifest_records_every_jsonl(self):
        m = core.manifest(self.dir, counts={"val": 2})
        self.assertEqual(set(m["files"]), {"val.jsonl"})
        self.assertEqual(m["files"]["val.jsonl"]["md5"], core.md5_file(self.path))
        self.assertEqual(m["counts"], {"val": 2})

    def test_stats_describe_the_build(self):
        s = core.stats(self.path)
        self.assertEqual(s["problems"], 2)
        self.assertEqual(s["tests"], 4)                       # 2 per problem
        self.assertEqual(s["by_kind"], {"stdin": 1, "functional": 1})
        self.assertEqual(s["by_difficulty"], {"easy": 1, "mid": 1})
        self.assertEqual(s["contest_date_range"],
                         ["2024-06-01T00:00:00", "2025-03-01T00:00:00"])
        self.assertIn("problems", core.format_stats(s))


# ── registry ───────────────────────────────────────────────────────────────────

class TestRegistry(unittest.TestCase):
    def test_built_in_datasets_are_registered(self):
        self.assertEqual(ds.available(),
                         ["apps", "gsm8k", "guess_number", "humaneval", "if_multi", "lcb_v6",
                          "taco"])

    def test_unknown_dataset_names_the_registered_ones(self):
        with self.assertRaises(KeyError) as cm:
            ds.get("mmlu")
        self.assertIn("lcb_v6", str(cm.exception))

    def test_registering_a_duplicate_name_is_refused(self):
        with self.assertRaises(ValueError):
            ds.register(ds.DatasetSpec(name="lcb_v6", load=None, convert=None))

if __name__ == "__main__":
    unittest.main(verbosity=2)

# ── apps/taco build ────────────────────────────────────────────────────────────

class TestAppsTacoBuild(unittest.TestCase):
    """The APPS/TACO recipe, on fixtures. No network: sources are passed in explicitly."""

    def setUp(self):
        import pandas as pd
        self.dir = tempfile.mkdtemp()
        self.apps = os.path.join(self.dir, "apps")
        self.taco = os.path.join(self.dir, "taco")
        self.out = os.path.join(self.dir, "out")
        os.makedirs(self.apps)
        os.makedirs(self.taco)

        def io():
            return json.dumps({"inputs": ["1\n"], "outputs": ["2\n"]})
        # "shared" appears in BOTH sources — global dedup must keep exactly one
        write_rows(os.path.join(self.apps, "train.jsonl"), [
            {"question": "shared", "difficulty": "interview", "starter_code": "",
             "input_output": io()},
            {"question": "apps-only", "difficulty": "introductory", "starter_code": "",
             "input_output": io()},
            {"question": "no-tests", "difficulty": "interview", "starter_code": "",
             "input_output": "{}"},
            # every test hits reward.py's empty-sub-list rule -> ungradable
            {"question": "ungradable", "difficulty": "interview", "starter_code": "",
             "input_output": json.dumps(
                 {"fn_name": "f", "inputs": [[1, [[], []]]], "outputs": [0]})},
        ])
        pd.DataFrame([
            {"question": "shared", "difficulty": "MEDIUM", "starter_code": "",
             "input_output": io()},
            {"question": "taco-only", "difficulty": "VERY_HARD", "starter_code": "",
             "input_output": io()},
        ]).to_parquet(os.path.join(self.taco, "train-00000-of-00001.parquet"))

    def build(self, **kw):
        return apps_taco.build(self.out, log=core.quiet,
                               apps_dirpath=self.apps, taco_dirpath=self.taco, **kw)

    def rows(self):
        out = []
        for split in ("train", "val"):
            p = os.path.join(self.out, f"apps_taco_{split}.jsonl")
            out += [(split, r) for r in ds.read_jsonl(p)]
        return out

    def question(self, row):
        return row["input"][1]["content"]

    def test_dedup_is_global_not_per_source(self):
        """'shared' is in both files; data.py's per-source dedup emitted it twice."""
        self.build()
        qs = [self.question(r) for _, r in self.rows()]
        self.assertEqual(qs.count("shared"), 1)
        self.assertIn("apps-only", qs)

    def test_filters_apply_after_dedup_not_before(self):
        """The rule that makes this build ~984 problems smaller than data.py's.

        A shared problem gets ONE canonical row (first source wins) and the difficulty
        filter is applied to that row. data.py filters first, so an out-of-scope APPS copy
        can be re-admitted by its TACO copy under a different label — and the two sources
        disagree on difficulty for 3,134 shared problems.
        """
        import pandas as pd
        io = json.dumps({"inputs": ["1\n"], "outputs": ["2\n"]})
        # same question, hard in APPS (out of train scope) and easy in TACO (in scope)
        write_rows(os.path.join(self.apps, "train.jsonl"), [
            {"question": "disputed", "difficulty": "competition", "starter_code": "",
             "input_output": io}])
        pd.DataFrame([{"question": "disputed", "difficulty": "EASY", "starter_code": "",
                       "input_output": io}]).to_parquet(
            os.path.join(self.taco, "train-00000-of-00001.parquet"))
        self.build()
        rows = [r for _, r in self.rows() if self.question(r) == "disputed"]
        # APPS wins; its 'hard' label keeps it out of train entirely (val allows hard)
        self.assertTrue(all(r["source"] == "apps" for r in rows))
        self.assertTrue(all(r["difficulty"] == "hard" for r in rows))

    def test_train_includes_hard_but_never_unknown(self):
        """The default trains on all three graded bands; `unknown` is never one of them.

        `hard` moved INTO train so the default build reproduces the split the shipped
        apps/taco recipes are tuned on. `unknown` stays out either way: it is its own bucket
        precisely because nobody has said what it is, and training on unlabelled difficulty
        would silently mix it into whatever band the sampler weights assume.
        """
        self.build()
        train = [r for split, r in self.rows() if split == "train"]
        self.assertTrue(train, "the fixture built no training rows")
        self.assertTrue(all(r["difficulty"] in ("easy", "mid", "hard") for r in train))
        self.assertNotIn("unknown", [r["difficulty"] for r in train])

    def test_the_older_two_band_split_is_still_buildable(self):
        """`hard` out of train on request — the transfer measurement, and the one with a
        recorded fingerprint."""
        self.build(train_difficulties=("easy", "mid"))
        train = [r for split, r in self.rows() if split == "train"]
        self.assertTrue(all(r["difficulty"] in ("easy", "mid") for r in train))
        # 'taco-only' is VERY_HARD -> hard: present in val, absent from this train split
        self.assertNotIn("taco-only", [self.question(r) for r in train])

    def test_val_is_partitioned_by_difficulty(self):
        """The per-level files the eval datasets point at, and they must re-merge."""
        self.build()
        pooled = list(ds.read_jsonl(os.path.join(self.out, "apps_taco_val.jsonl")))
        parts = []
        for level in ("easy", "mid", "hard"):
            p = os.path.join(self.out, f"apps_taco_val_{level}.jsonl")
            self.assertTrue(os.path.exists(p), f"missing {p}")
            parts += list(ds.read_jsonl(p))
        self.assertEqual(len(parts), len(pooled))

    def test_first_source_wins_a_duplicate(self):
        self.build()
        shared = [r for _, r in self.rows() if self.question(r) == "shared"]
        self.assertEqual(shared[0]["source"], "apps")     # apps is read first

    def test_ungradable_problems_are_dropped(self):
        m = self.build()
        self.assertNotIn("ungradable", [self.question(r) for _, r in self.rows()])
        self.assertEqual(m["counts"]["by_source"]["apps"]["ungradable"], 1)
        self.assertEqual(m["counts"]["by_source"]["apps"]["no_tests"], 1)

    def test_split_follows_the_question_hash(self):
        self.build()
        for split, row in self.rows():
            expected = "val" if apps_taco.val_bucket(self.question(row)) else "train"
            self.assertEqual(split, expected)

    def test_is_deterministic(self):
        self.build()
        first = {f: core.md5_file(os.path.join(self.out, f))
                 for f in os.listdir(self.out) if f.endswith(".jsonl")}
        self.out = os.path.join(self.dir, "out2")
        self.build()
        second = {f: core.md5_file(os.path.join(self.out, f))
                  for f in os.listdir(self.out) if f.endswith(".jsonl")}
        self.assertEqual(first, second)

    def test_rows_are_schema_valid(self):
        self.build()
        for _, row in self.rows():
            self.assertEqual(ds.validate_row(row), [])


class TestGradable(unittest.TestCase):
    """`gradable` asks reward.py what it will actually run, not what the label contains."""

    def test_a_normal_label_is_gradable(self):
        self.assertTrue(apps_taco.gradable(label(["1\n"], ["2\n"])))

    def test_empty_inputs_are_not(self):
        self.assertFalse(apps_taco.gradable(label([], [])))

    def test_args_with_empty_sublists_are_not(self):
        """reward.py skips these (they make model code raise IndexError). If every test in
        a problem is skipped it arrives at the grader with nothing to run — unsolvable."""
        self.assertFalse(apps_taco.gradable(
            json.dumps({"fn_name": "f", "inputs": [[1, [[], []]]], "outputs": [0]})))

    def test_a_problem_keeps_its_gradable_tests(self):
        self.assertTrue(apps_taco.gradable(json.dumps(
            {"fn_name": "f", "inputs": [[1, [[], []]], [2, [[3]]]], "outputs": [0, 1]})))


class TestAppsTacoSources(unittest.TestCase):
    def test_env_vars_override_path_resolution(self):
        os.environ["APPS_DIR"] = "/tmp/apps-here"
        os.environ["TACO_DIR"] = "/tmp/taco-here"
        try:
            self.assertEqual(apps_taco.apps_dir(), "/tmp/apps-here")
            self.assertEqual(apps_taco.taco_dir(), "/tmp/taco-here")
        finally:
            del os.environ["APPS_DIR"], os.environ["TACO_DIR"]

    def test_missing_taco_source_is_a_clear_error(self):
        with self.assertRaises(core.DatasetError) as cm:
            list(apps_taco.load_taco(tempfile.mkdtemp()))
        self.assertIn("no TACO parquet", str(cm.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)


# ── humaneval ──────────────────────────────────────────────────────────────────

class TestHumanEval(unittest.TestCase):
    """The odd dataset: assert-based grading, no inputs/outputs, never trained on."""

    REC = {"prompt": "def add(a, b):\n    ", "test": "def check(f):\n    assert f(1,2)==3",
           "entry_point": "add", "task_id": "HumanEval/0"}

    def test_label_carries_the_assert_harness_not_test_cases(self):
        row = ds.convert("humaneval", self.REC)
        io = json.loads(row["label"])
        self.assertEqual(io["entry_point"], "add")
        self.assertIn("assert", io["humaneval_test"])
        self.assertNotIn("inputs", io)

    def test_reward_understands_the_shape(self):
        """The contract that makes the exemption safe — reward.py special-cases it."""
        from crusoe.post_training_cookbook.scoring import reward
        cases = reward.parse_test_cases(json.loads(ds.convert("humaneval", self.REC)["label"]))
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["expected"], "PASS")
        self.assertEqual(cases[0]["entry_point"], "add")

    def test_schema_accepts_it_despite_having_no_inputs(self):
        self.assertEqual(ds.validate_row(ds.convert("humaneval", self.REC)), [])

    def test_prompt_asks_for_a_completion_not_a_stdin_program(self):
        row = ds.convert("humaneval", self.REC)
        self.assertIn("Complete the following Python function:", row["input"][1]["content"])
        self.assertEqual(row["input"][0]["content"], ds.SYSTEM_PROMPT)

    def test_a_short_upstream_release_fails_the_build(self):
        """164 is the whole benchmark; a partial eval set would silently shift the metric."""
        real, humaneval.load = humaneval.load, lambda *a, **k: [self.REC]
        try:
            with self.assertRaises(core.DatasetError) as cm:
                humaneval.build(tempfile.mkdtemp(), log=core.quiet)
            self.assertIn("164", str(cm.exception))
        finally:
            humaneval.load = real


class TestGuessNumber(unittest.TestCase):
    """The corpus is a seeded permutation, so it is checkable OFFLINE — and that is the point:
    upstream regenerates it in-process on every run, so "the same data" used to be a property
    of a library version nobody pinned."""

    def test_the_split_is_sample_not_shuffle(self):
        """THE BUG A PORT WALKS INTO. `random.Random(0).shuffle(list(range(1024)))` and
        `random.Random(0).sample(range(0, 1024), 1024)` are DIFFERENT algorithms and give
        different orderings for the same seed. Upstream uses `sample`. A port that reached for
        the more obvious `shuffle` would reproduce the row COUNTS exactly and train on an
        entirely different split from upstream's, with nothing signalling it."""
        import random
        train, test = guess_number.split_numbers()
        shuffled = list(range(1024))
        random.Random(0).shuffle(shuffled)
        self.assertNotEqual(train, shuffled[:921],
                            "split matches shuffle — it must match upstream's rng.sample")
        self.assertEqual(train, random.Random(0).sample(range(0, 1024), 1024)[:921])

    def test_the_split_sizes_are_upstreams(self):
        train, test = guess_number.split_numbers()
        self.assertEqual((len(train), len(test)), (921, 103))

    def test_train_and_test_are_disjoint_and_cover_the_space(self):
        train, test = guess_number.split_numbers()
        self.assertEqual(set(train) & set(test), set())
        self.assertEqual(sorted(train + test), list(range(1024)))

    def test_the_prompt_is_system_only(self):
        """Upstream renders `[system_prompt] + turns` with `turns` empty, so the first
        observation carries NO user message. Inventing one changes the trained prompt."""
        row = guess_number.convert({"target": 7})
        self.assertEqual([m["role"] for m in row["input"]], ["system"])

    def test_the_label_carries_the_bounds_not_just_the_target(self):
        row = guess_number.convert({"target": 7})
        decoded = json.loads(row["label"])
        self.assertEqual(decoded["guess_number_target"], 7)
        self.assertEqual((decoded["lower_bound"], decoded["upper_bound"]), (0, 1024))

    def test_a_target_outside_the_bounds_is_dropped_not_shipped(self):
        self.assertIsNone(guess_number.convert({"target": 4096}))
        self.assertIsNone(guess_number.convert({"target": -1}))
        self.assertIsNone(guess_number.convert({"target": "12"}))

    def test_rows_are_schema_valid(self):
        for target in (0, 1, 512, 1023):
            self.assertEqual(ds.validate_row(guess_number.convert({"target": target})), [])

    def test_a_label_whose_target_escapes_its_bounds_is_refused_by_the_schema(self):
        row = guess_number.convert({"target": 7})
        row["label"] = json.dumps({"guess_number_target": 2000,
                                   "lower_bound": 0, "upper_bound": 1024})
        self.assertTrue(ds.validate_row(row), "an unwinnable episode must not validate")

    def test_the_build_is_deterministic_and_matches_its_recorded_fingerprint(self):
        d = tempfile.mkdtemp()
        guess_number.build(d, log=core.quiet)
        self.assertTrue(ds.check("guess_number", d).ok)

    def test_an_empty_side_is_refused(self):
        with self.assertRaises(core.DatasetError):
            guess_number.build(tempfile.mkdtemp(), train_fraction=1.0, log=core.quiet)


class TestCardsAndCodeAgree(unittest.TestCase):
    """The registry and the dataset cards must not drift apart.

    A dataset nobody documented is a dataset nobody can judge: its contamination verdict is
    what decides whether an absolute may be reported at all, and that decision cannot live
    only in someone's head. So a dataset card name is a field on DatasetSpec, and these tests make it
    an invariant rather than a habit.
    """

    def test_every_registered_dataset_names_a_card(self):
        import crusoe.post_training_cookbook.datasets as ds

        missing = [n for n in ds.available() if not ds.get(n).card]
        self.assertEqual(missing, [], f"registered but undocumented: {missing}")

    def test_the_row_schema_is_what_the_consumers_expect(self):
        """The six fields are the contract data.py batches on and scoring/ grades on.

        If this breaks, a dataset can still build and a run can still start — and the
        difficulty weighting will silently do nothing. That is the failure mode worth a test.
        """
        from crusoe.post_training_cookbook.datasets import schema

        row = schema.make_row(
            input=[{"role": "user", "content": "x"}],
            label=json.dumps({"inputs": ["1\n"], "outputs": ["2\n"]}),
            source="apps", difficulty="easy", difficulty_raw="introductory")
        for key in ("input", "label", "source", "difficulty",
                    "difficulty_raw", "difficulty_level"):
            self.assertIn(key, row, f"row schema lost {key!r} — data.py or scoring/ reads it")
        self.assertEqual(schema.validate_row(row), [])


class TestDifficultyBandsAreReachable:
    """The two apps/taco splits differ only in where `hard` goes, and both are real.

    Default: train on easy+mid, hold `hard` out for val, the corpus the recorded fingerprint
    describes. The shipped recipes use `hard` in TRAIN as well (the apps-taco-v2 shape). That second
    split was reachable from Python and NOT from the CLI, so the corpus the shipped recipes train on
    could not be rebuilt without writing a script. These tests hold both open.
    """

    def test_the_default_is_the_three_band_split(self):
        """The default trains on all three bands (the apps-taco-v2 shape).

        The point is reproducibility — the shipped apps/taco recipes
        use this split, so a default that excluded `hard` from train made those numbers
        unreachable from the default build. `hard` stays in VAL as well, so the per-band val
        columns the model x dataset cards report are unaffected.
        """
        from crusoe.post_training_cookbook.datasets.sources import apps_taco

        assert apps_taco.TRAIN_DIFFICULTIES == ("easy", "mid", "hard")
        assert apps_taco.VAL_DIFFICULTIES == ("easy", "mid", "hard")

    def test_the_fingerprint_follows_the_split_it_describes(self):
        """A baseline recorded for one split must never be applied to another.

        This is the trap the keying removes: the recorded hashes describe the easy+mid build,
        so a single EXPECTED_MD5 constant would now be silently checking a three-band corpus
        against a two-band baseline. An unrecorded split yields `{}`, which `verify` reports as
        `baseline_missing` — loud, not vacuous.
        """
        from crusoe.post_training_cookbook.datasets.core import verify
        from crusoe.post_training_cookbook.datasets.sources import apps_taco

        assert apps_taco.fingerprint_for(("easy", "mid"))["md5"], "the recorded baseline is gone"
        assert apps_taco.fingerprint_for(("easy", "mid", "hard"))["md5"], (
            "the default split's baseline is gone — it was recorded from a build of this code")
        # The two must differ on train and AGREE on val: the split only moves `hard` into
        # train, so the val side is a property of the hash split, not of the filter.
        two, three = (apps_taco.fingerprint_for(b)["md5"]
                      for b in (("easy", "mid"), ("easy", "mid", "hard")))
        assert two["apps_taco_train.jsonl"] != three["apps_taco_train.jsonl"]
        for name in ("apps_taco_val.jsonl", "apps_taco_val_easy.jsonl",
                     "apps_taco_val_mid.jsonl", "apps_taco_val_hard.jsonl"):
            assert two[name] == three[name], f"{name} should not depend on the train filter"
        # An unrecorded split still yields an empty baseline, reported loudly.
        assert apps_taco.fingerprint_for(("easy",)) == {}
        assert verify("/tmp/does-not-matter", {}, {}).baseline_missing is True

    def test_check_reads_the_split_out_of_the_builds_own_manifest(self, tmp_path):
        """`--check` on a deliberately non-default corpus must use THAT split's baseline."""
        import json

        from crusoe.post_training_cookbook.datasets import check
        from crusoe.post_training_cookbook.datasets.sources import apps_taco

        # A split nobody recorded: reported as missing, never as a pass.
        (tmp_path / "MANIFEST.json").write_text(
            json.dumps({"constants": {"train_difficulties": ["easy"]}}))
        assert check("apps", str(tmp_path)).baseline_missing is True

        # A split that IS recorded: checked against ITS baseline, not the default's.
        (tmp_path / "MANIFEST.json").write_text(
            json.dumps({"constants": {"train_difficulties": ["easy", "mid"]}}))
        result = check("apps", str(tmp_path))
        assert result.baseline_missing is False
        want = apps_taco.fingerprint_for(("easy", "mid"))["bytes"]["apps_taco_train.jsonl"]
        assert any(e[-1] == want for e in result.entries), (
            "check used the default baseline instead of the split named in the manifest")
        assert not result.ok, "no files are present, so nothing should verify"

    def test_the_cli_can_ask_for_the_v2_split(self, monkeypatch):
        """`--train-difficulties easy mid hard` must reach the builder as a keyword."""
        from crusoe.post_training_cookbook.datasets import __main__ as cli

        captured = {}
        monkeypatch.setattr(cli, "build",
                            lambda name, outdir, **kw: captured.update(kw) or {"files": {}})
        assert cli.main(["apps", "--outdir", "/tmp/unused",
                         "--train-difficulties", "easy", "mid", "hard"]) == 0
        assert captured["train_difficulties"] == ("easy", "mid", "hard")

    def test_an_option_a_dataset_does_not_take_is_refused_by_name(self):
        """Not a TypeError from deep inside: the message must name what the build accepts."""
        import pytest as _pytest

        from crusoe.post_training_cookbook.datasets import build
        from crusoe.post_training_cookbook.datasets.core import DatasetError

        with _pytest.raises(DatasetError, match="does not take train_difficulties"):
            build("lcb_v6", "/tmp/unused", train_difficulties=("easy",))
