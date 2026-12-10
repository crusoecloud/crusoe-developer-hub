"""The instruction-following corpus, to the same bar the code datasets are held to.

WHY A FILE OF ITS OWN. `if_multi` shipped with a complete four-file fingerprint and no tests
at all beyond appearing in `available()` — while apps/taco, lcb_v6 and humaneval each have a
convert/build suite in test_datasets.py. That asymmetry is the risk: this source's `convert`
is the only one that must handle TWO upstream shapes and write a different grader registry
for each, and `build` is the only one that passes a non-default `source=` — which lands IN
the row and therefore in the md5 the fingerprint pins.

No network: `load` is monkeypatched everywhere, as it is for the other sources. That buys
determinism and speed, and it means these tests CANNOT tell you the real corpus still
reproduces — they prove the builder is deterministic and that `--check` rejects a wrong
build, not that a real rebuild matches the recorded bytes. The upstreams are unpinned
(`load_dataset` with no `revision=`), so that second question is real and only a rebuild
answers it:

    REBUILT FROM UPSTREAM from the installed wheel in a clean venv: all four files bit-exact
    against EXPECTED_MD5 / EXPECTED_BYTES, row counts 93,924 / 256 / 300 / 541 as
    documented, `--check` rc=0. Upstream drift between the two builds did not move them.

Re-run it (~10 min, a few hundred MB) when a fingerprint is added or upstream is suspected:

    python -m crusoe.post_training_cookbook.datasets if_multi --outdir <dir> --check
"""
from __future__ import annotations

import json

import pytest

import crusoe.post_training_cookbook.datasets as ds
from crusoe.post_training_cookbook.datasets import core
from crusoe.post_training_cookbook.datasets.sources import if_multi

# ── fixtures: the two upstream shapes ──────────────────────────────────────────

TRAIN_REC = {
    "messages": [{"role": "user", "content": "Write a haiku about NFS."}],
    # constraints arrive NESTED per group, and both lists have to be flattened together
    "ground_truth": [
        {"instruction_id": ["punctuation:no_comma"], "kwargs": [{}]},
        {"instruction_id": ["length_constraints:number_words"],
         "kwargs": [{"num_words": 17, "relation": "less than"}]},
    ],
}

EVAL_REC = {
    "prompt": "Summarise this in all lowercase.",
    "instruction_id_list": ["change_case:english_lowercase"],
    "kwargs": [{}],
}


def _label_of(row):
    return json.loads(row["label"])


# ── convert: two shapes, two registries ────────────────────────────────────────

def test_the_train_shape_flattens_nested_groups_in_order():
    row = if_multi.convert(TRAIN_REC)
    label = _label_of(row)
    assert label["instruction_ids"] == ["punctuation:no_comma",
                                        "length_constraints:number_words"]
    assert label["kwargs"] == [{}, {"num_words": 17, "relation": "less than"}]
    assert row["n_constraints"] == 2


def test_the_train_shape_is_graded_by_ifevalg_and_the_eval_shape_by_ifbench():
    """WHICH REGISTRY TRAVELS IN THE ROW, and getting it wrong is silent: an id the registry
    does not know makes the row unsatisfiable by any output rather than raising at build."""
    assert _label_of(if_multi.convert(TRAIN_REC))["registry"] == "ifevalg"
    assert _label_of(if_multi.convert(EVAL_REC))["registry"] == "ifbench"


def test_the_label_carries_the_prompt_the_checkers_judge():
    # Several checkers declare a `prompt` arg and are re-described with it at grade time,
    # so a label without the prompt scores those constraints against nothing.
    assert _label_of(if_multi.convert(TRAIN_REC))["prompt"] == TRAIN_REC["messages"][0]["content"]
    assert _label_of(if_multi.convert(EVAL_REC))["prompt"] == EVAL_REC["prompt"]


def test_kwargs_are_padded_to_the_id_count():
    """`ifeval.verify` zips ids and kwargs STRICTLY; a short list would raise at grade time,
    one row into a run, rather than here."""
    rec = {"prompt": "p", "instruction_id_list": ["a:b", "c:d", "e:f"], "kwargs": [{"x": 1}]}
    assert _label_of(if_multi.convert(rec))["kwargs"] == [{"x": 1}, {}, {}]


def test_a_stringified_ground_truth_is_parsed():
    """Upstream ships `ground_truth` as a repr string on some rows."""
    rec = dict(TRAIN_REC, ground_truth=str(TRAIN_REC["ground_truth"]))
    assert _label_of(if_multi.convert(rec))["instruction_ids"] == \
        _label_of(if_multi.convert(TRAIN_REC))["instruction_ids"]


@pytest.mark.parametrize("rec, why", [
    (dict(TRAIN_REC, ground_truth="not a literal ["), "unparseable ground_truth"),
    (dict(TRAIN_REC, ground_truth=[]), "no constraints"),
    (dict(TRAIN_REC, messages=[]), "no prompt"),
    ({"prompt": "", "instruction_id_list": ["a:b"]}, "eval row with no prompt"),
    ({"prompt": "p", "instruction_id_list": []}, "eval row with no constraints"),
])
def test_an_unusable_record_is_dropped_not_half_built(rec, why):
    assert if_multi.convert(rec) is None, why


def test_the_row_is_schema_valid_and_carries_no_difficulty():
    """These problems have no upstream difficulty and none can be inferred, so the three
    difficulty fields are ABSENT rather than padded with "unknown" — padding them would put a
    band in the corpus that data.py's difficulty_weights would then sample on."""
    row = if_multi.convert(TRAIN_REC)
    assert ds.validate_row(row) == []
    assert "difficulty" not in row and "difficulty_level" not in row


def test_there_is_no_system_prompt():
    """The code sources share schema.SYSTEM_PROMPT, which instructs a python code block —
    the opposite of this task. The user turn is the raw prompt and nothing precedes it."""
    row = if_multi.convert(TRAIN_REC)
    assert [m["role"] for m in row["input"]] == ["user"]


# ── the grader actually accepts what the builder writes ────────────────────────

def test_a_built_row_is_gradable_by_the_vendored_registry():
    """The corpus-to-grader join, end to end: ifevalg is what `IF_multi_constraints_upto5`
    was generated against, and this is the assertion that says so in code rather than in a
    comment. Needs the `ifeval` extra (the checkers' own dependencies)."""
    pytest.importorskip("langdetect", reason="the `ifeval` extra is not installed")
    from crusoe.post_training_cookbook.scoring.ifeval import score_if

    row = if_multi.convert(TRAIN_REC)
    out = score_if("clouds drift over disks\nthe mount hangs and then returns\n"
                   "silence on the wire", row["label"])
    assert out["category"] == "ok"                 # not parse_error, not no_constraints
    assert out["n_constraints"] == 2
    assert set(out["per_id"]) == set(_label_of(row)["instruction_ids"])


# ── the md5 split ──────────────────────────────────────────────────────────────

def test_the_split_is_a_partition_of_the_corpus():
    """By md5 of the PROMPT, not by position: a prompt lands on exactly one side however
    upstream reorders its release, and the same prompt lands there on every rebuild."""
    prompts = [f"prompt {i}" for i in range(400)]
    val = [p for p in prompts if if_multi.in_val(p)]
    train = [p for p in prompts if not if_multi.in_val(p)]
    assert len(val) + len(train) == len(prompts)
    assert not set(val) & set(train)
    assert val, "a 400-prompt sample should land some rows in a 1/64 slice"
    assert all(if_multi.in_val(p) for p in val)          # stable across calls


def test_mod_zero_means_no_val_slice_rather_than_every_row():
    assert if_multi.in_val("anything", mod=0) is False


# ── build ──────────────────────────────────────────────────────────────────────

def _fake_load(monkeypatch, train_recs, ifbench_recs=(EVAL_REC,), ifeval_recs=(EVAL_REC,)):
    sets = {"train": list(train_recs), "ifbench": list(ifbench_recs),
            "ifeval": list(ifeval_recs)}
    monkeypatch.setattr(if_multi, "load", lambda which="train": sets[which])


def _corpus(n=256):
    """Enough distinct prompts that the 1/64 md5 slice is non-empty."""
    return [dict(TRAIN_REC, messages=[{"role": "user", "content": f"task {i}"}])
            for i in range(n)]


def test_build_writes_the_four_files_the_recipes_name(tmp_path, monkeypatch):
    """These names are not free: the shipped ifbench recipes point `paths.data`,
    `paths.val_data` and `logging.eval_datasets` at exactly these files."""
    _fake_load(monkeypatch, _corpus())
    if_multi.build(str(tmp_path), log=core.quiet)
    assert sorted(p.name for p in tmp_path.glob("*.jsonl")) == [
        "if_train.jsonl", "if_val_indist.jsonl", "ifbench_test.jsonl", "ifeval.jsonl"]


def test_the_eval_sets_are_written_with_their_own_source(tmp_path, monkeypatch):
    """`source` is IN the row, so it changes the bytes and therefore the fingerprint. The
    default is the train corpus; build must override it per eval set."""
    _fake_load(monkeypatch, _corpus())
    if_multi.build(str(tmp_path), log=core.quiet)
    sources = {f.name: {json.loads(line)["source"] for line in f.read_text().splitlines()}
               for f in tmp_path.glob("*.jsonl")}
    assert sources["if_train.jsonl"] == {"if_multi"}
    assert sources["if_val_indist.jsonl"] == {"if_multi"}
    assert sources["ifbench_test.jsonl"] == {"ifbench"}
    assert sources["ifeval.jsonl"] == {"ifeval"}


def test_val_max_caps_the_slice_and_none_keeps_all_of_it(tmp_path, monkeypatch):
    """256 is not a tidy default — the IFBench recipes measure on the first 256
    of the slice, because the retired CLI was invoked with `--max-examples 256`."""
    _fake_load(monkeypatch, _corpus(4096))
    if_multi.build(str(tmp_path), val_max=3, log=core.quiet)
    capped = len((tmp_path / "if_val_indist.jsonl").read_text().splitlines())
    assert capped == 3

    if_multi.build(str(tmp_path), val_max=None, log=core.quiet)
    whole = len((tmp_path / "if_val_indist.jsonl").read_text().splitlines())
    assert whole > capped


def test_an_empty_side_of_the_split_fails_the_build(tmp_path, monkeypatch):
    """Training on an empty file fails much later and much less clearly."""
    _fake_load(monkeypatch, _corpus(2))
    with pytest.raises(core.DatasetError, match="empty side"):
        if_multi.build(str(tmp_path), val_hash_mod=100_000, log=core.quiet)


def test_the_build_is_reproducible_byte_for_byte(tmp_path, monkeypatch):
    """What `--check` rests on: the same inputs must produce the same md5, or the recorded
    fingerprint is checking the weather."""
    _fake_load(monkeypatch, _corpus())
    a = if_multi.build(str(tmp_path / "a"), log=core.quiet)
    b = if_multi.build(str(tmp_path / "b"), log=core.quiet)
    assert {n: f["md5"] for n, f in a["files"].items()} == \
           {n: f["md5"] for n, f in b["files"].items()}


def test_check_fails_when_the_build_is_not_the_recorded_corpus(tmp_path, monkeypatch):
    """The fingerprints in this module were recorded from the real upstream sets; a build
    from anything else must FAIL `--check` rather than pass it quietly."""
    _fake_load(monkeypatch, _corpus())
    if_multi.build(str(tmp_path), log=core.quiet)
    assert not ds.check("if_multi", str(tmp_path)).ok


# ── registration: the same wiring the other four have ──────────────────────────

def test_it_is_registered_with_a_card_and_a_full_fingerprint():
    spec = ds.get("if_multi")
    assert spec.card == "crusoe/ifbench.md"
    assert set(spec.expected_md5) == set(spec.expected_bytes) == {
        "if_train.jsonl", "if_val_indist.jsonl", "ifbench_test.jsonl", "ifeval.jsonl"}
