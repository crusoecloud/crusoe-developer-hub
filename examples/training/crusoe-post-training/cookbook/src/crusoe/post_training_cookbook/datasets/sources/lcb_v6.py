"""LiveCodeBench v6 — the dataset-specific half of the build.

Everything generic (JSONL io, normalisation, splitting, manifests, verification) is in
core.py. This module holds only what is true of LCB and nothing else: where the shards
live, how private tests are encoded, how the two problem types map onto the one reward
contract, and which ceilings each split uses.

Train is trimmed, eval is not: eval must stay comparable to a published pass@1, so it
keeps every test. lcb_v6/README.md has the measurements behind that.
"""

import base64
import json
import os
import pickle
import re
import zlib

from .. import core
from ..registry import DatasetSpec, register
from ..schema import build_messages, make_row

NAME = "lcb_v6"

SHARDS = ["test.jsonl", "test2.jsonl", "test3.jsonl",
          "test4.jsonl", "test5.jsonl", "test6.jsonl"]

HF_REPO = "livecodebench/code_generation_lite"

DIFF_MAP = {"easy": "easy", "medium": "mid", "hard": "hard"}

# ── Constants. Changing any of these changes the dataset; refresh the fingerprint if you do.

VAL_DATE_CUTOFF = "2025-01-01T00:00:00"   # >= cutoff is held out (contamination-resistant)
TRAIN_MAX_TEST_BYTES = 100_000     # trimmed: 80.4 % of tests, 49 MB
VAL_MAX_TEST_BYTES = 16_000_000    # untrimmed: 100 % of tests, 315 MB
# Size is the only filter — never a count cap. `solved` requires every test to pass, so
# capping the COUNT makes problems easier and inflates pass@1. The byte ceilings are cost
# trades: they bound dataset size, and no single test in the release exceeds VAL's.

# Fingerprint of a known-good build. A mismatch means upstream moved or a constant above
# was edited — investigate before training on the result.
# INHERITED, not earned here: these hashes were recorded by an earlier build of this loader,
# not by a build run from this tree. The build path is unchanged and covered by tests, but until
# a build here passes `--check`, read a first-build mismatch as "this port drifted", not
# "upstream moved".
EXPECTED_MD5 = {
    "lcb_v6_train_trim.jsonl": "fc9912923e3d0ccb20a975aa3d5f8d50",
    "lcb_v6_val_full.jsonl":   "b52e0130bdde1b1b066cde24fe69a2f5",
    "lcb_v6_val_easy.jsonl":   "1fb03c5daf424f1c90fc6c4e26997ac4",
    "lcb_v6_val_mid.jsonl":    "33d4675c36dfc3376b6e9b47e90e0056",
    "lcb_v6_val_hard.jsonl":   "1a52e5dab97241c743e1f7bbbaef705f",
}
EXPECTED_BYTES = {
    "lcb_v6_train_trim.jsonl":  48_891_865,   # 873 problems, 16,616 tests (80.4 %)
    "lcb_v6_val_full.jsonl":   315_403_023,   # 182 problems,  6,969 tests (100 %)
    "lcb_v6_val_easy.jsonl":       413_832,   #  45 problems
    "lcb_v6_val_mid.jsonl":    135_647_939,   #  55 problems
    "lcb_v6_val_hard.jsonl":   179_341_252,   #  82 problems
}

# --eval-all only: verified when present, ignored when absent, so a default build does not
# fail `check` over an artefact nobody asked for.
OPTIONAL_MD5 = {
    "lcb_v6_all_full.jsonl": "a8a74a6f5f93ca27ef3ca14cd2945735",
}
OPTIONAL_BYTES = {
    "lcb_v6_all_full.jsonl": 9_772_476_621,   # 1,055 problems, 27,632 tests (100 %)
}


# ── load ───────────────────────────────────────────────────────────────────────

def load(shards=SHARDS, repo=HF_REPO):
    """Fetch and parse the raw upstream shards.

    LCB ships private tests as base64 -> zlib -> pickle -> JSON string, and datasets>=4
    dropped script-based loading, so we pull the raw shards via huggingface_hub and decode
    them ourselves (see decode_private).

    ~4.2 GB of shards; set HF_HOME to a shared cache so it is fetched once per node.
    """
    from huggingface_hub import hf_hub_download

    recs = []
    for shard in shards:
        p = hf_hub_download(repo, shard, repo_type="dataset")
        with open(p) as f:
            recs.extend(json.loads(line) for line in f)
    return recs


def decode_private(s):
    """base64 -> zlib -> pickle -> JSON -> list[{input, output, testtype}]."""
    return json.loads(pickle.loads(zlib.decompress(base64.b64decode(s.encode("utf-8")))))


# ── convert ────────────────────────────────────────────────────────────────────

def wrap_output(out):
    """Wrap a functional output so reward.py's len-1 unwrap recovers the true value.

    reward.parse_test_cases does `expected = json.loads(out)` then, if it is a list of
    length 1, `expected = expected[0]`. Storing json.dumps([value]) therefore yields
    `value` for every type — matching APPS's own "[value]" convention.
    """
    try:
        val = json.loads(out)
    except (json.JSONDecodeError, ValueError):
        val = out                      # non-JSON output: keep the raw string
    return json.dumps([val])


def build_label(rec, tests):
    """The input_output JSON string that becomes our reward ground truth.

    TWO PROBLEM TYPES, ONE REWARD CONTRACT. reward.parse_test_cases is APPS-shaped, so both
    LCB types map onto it: stdin problems get inputs=[stdin]/outputs=[stdout] and no fn_name;
    functional problems take fn_name from starter_code, pass newline-separated JSON args, and
    wrap the output in a 1-element list. Changing either representation changes APPS/TACO
    grading too, because they share reward.py.

    Returns None when the problem cannot be graded (no usable tests, or a starter_code we
    cannot read a method name out of).
    """
    starter = rec["starter_code"].strip()
    if starter:                                        # functional (leetcode-style)
        m = re.search(r"def\s+(\w+)\s*\(\s*self", starter)
        if not m:
            return None
        inputs, outputs = [], []
        for t in tests:
            if t.get("testtype") != "functional":
                continue
            inputs.append(t["input"].split("\n"))      # each line = one JSON-encoded arg
            outputs.append(wrap_output(t["output"]))
        if not inputs:
            return None
        return json.dumps({"inputs": inputs, "outputs": outputs, "fn_name": m.group(1)})

    inputs = [t["input"] for t in tests if t.get("testtype") == "stdin"]
    outputs = [t["output"] for t in tests if t.get("testtype") == "stdin"]
    if not inputs:
        return None
    return json.dumps({"inputs": inputs, "outputs": outputs})


#: Every private-test decode that failed during the current build, so it can be REPORTED
#: rather than hidden. A drop turns a fully-tested problem into a public-tests-only one — a
#: materially easier problem that trains and evals as if it were fully tested — and the
#: fingerprint only catches it when the recorded baseline came from a clean decode.
_PRIVATE_DECODE_FAILURES: list[str] = []


def collect_tests(rec):
    """Public + private tests, deduplicated by (input, output), in upstream order."""
    pub = json.loads(rec["public_test_cases"])
    try:
        priv = decode_private(rec["private_test_cases"])
    except Exception as exc:
        # A silent [] here turns a fully-tested problem into a public-tests-only problem — a
        # materially easier one that then trains and evals as if it were fully tested. The
        # fingerprint only notices if the recorded baseline came from a clean decode, so this
        # counts and names the drop instead of swallowing it.
        _PRIVATE_DECODE_FAILURES.append(str(exc)[:120])
        priv = []
    seen, tests = set(), []
    for t in pub + priv:
        key = (t.get("input"), t.get("output"))
        if key not in seen:
            seen.add(key)
            tests.append(t)
    return tests


def convert(rec):
    """One raw LCB record -> one canonical row (or None if unusable)."""
    label = build_label(rec, collect_tests(rec))
    if label is None:
        return None
    return make_row(
        input=build_messages(rec["question_content"], rec["starter_code"]),
        label=label,
        source=NAME,
        difficulty=DIFF_MAP.get(rec["difficulty"], "unknown"),
        difficulty_raw=rec["difficulty"],
        lcb_question_id=rec["question_id"],
        platform=rec["platform"],
        contest_date=rec["contest_date"],
    )


# ── build ──────────────────────────────────────────────────────────────────────

def build_eval_all(outdir, log=core.log):
    """Write lcb_v6_all_full.jsonl — the whole release, every test, for eval only.

    Train and val at the VAL ceiling: normalize(train_raw) with val_full appended
    verbatim, so the val half stays byte-identical to the file you normally eval on.

    For BASE checkpoints only — a post-trained one would be scored on its own training
    data. Not for the parquet path either: it is past Arrow's 2 GB nested-column limit.
    Costs ~10 GB. See lcb_v6/README.md.
    """
    _PRIVATE_DECODE_FAILURES.clear()
    def out(n):
        return os.path.join(outdir, n)
    src, val_full, dst = (out("lcb_v6_train.jsonl"), out("lcb_v6_val_full.jsonl"),
                          out("lcb_v6_all_full.jsonl"))
    for p in (src, val_full):
        if not os.path.exists(p):
            raise core.DatasetError(
                f"{os.path.basename(p)} is missing — run the normal build first")

    log("eval-all: train (untrimmed) + val_full — full release, every test")
    st = core.normalize_file(src, dst, VAL_MAX_TEST_BYTES, id_field="lcb_question_id", log=log)
    appended = core.append_verbatim(dst, val_full)
    log(f"  appended {os.path.basename(val_full)} verbatim ({appended/1e6:.0f}MB) · "
        f"{os.path.getsize(dst)/1e9:.2f}GB total")
    return st


def build(outdir, log=core.log, eval_all=False):
    """load -> convert -> date split -> normalize -> difficulty split -> manifest.

    `eval_all` additionally writes lcb_v6_all_full.jsonl (see build_eval_all) — the whole
    release at the val ceiling, for evaluating a base checkpoint against a published
    full-release number. Off by default: it costs ~10 GB and is useless for training.

    Returns the manifest dict. The caller runs `check` afterwards; a build that cannot
    reproduce its recorded fingerprint is not a build you train on.
    """
    _PRIVATE_DECODE_FAILURES.clear()
    os.makedirs(outdir, exist_ok=True)
    def out(n):
        return os.path.join(outdir, n)

    log("1/3 convert")
    recs = load()
    train, val, dropped = [], [], 0
    for rec in recs:
        row = convert(rec)
        if row is None:
            dropped += 1
            continue
        (val if rec["contest_date"] >= VAL_DATE_CUTOFF else train).append(row)
    log(f"  loaded {len(recs)} problems -> train={len(train)} val={len(val)} dropped={dropped}")

    # No fast-eval subset: a full 182-problem val pass measures ~96 s (10.6 % of a 120-step
    # run's wall clock), so a subset would only add a number comparable to nothing published.
    for rows, name in ((train, "lcb_v6_train.jsonl"), (val, "lcb_v6_val.jsonl")):
        core.write_jsonl(out(name), rows)
        log(f"  wrote {len(rows):5d} -> {name}")

    log("2/3 normalize — train trimmed, val untrimmed")
    core.normalize_file(out("lcb_v6_train.jsonl"), out("lcb_v6_train_trim.jsonl"),
                        TRAIN_MAX_TEST_BYTES, id_field="lcb_question_id", log=log)
    core.normalize_file(out("lcb_v6_val.jsonl"), out("lcb_v6_val_full.jsonl"),
                        VAL_MAX_TEST_BYTES, id_field="lcb_question_id", log=log)

    log("3/3 split val_full by difficulty")
    _, counts = core.split_by_difficulty(out("lcb_v6_val_full.jsonl"), outdir,
                                         prefix="lcb_v6_val", log=log)

    if eval_all:
        build_eval_all(outdir, log=log)

    # A dropped private-test set is not a rounding error: that problem trains and evals as
    # a public-tests-only problem, which is materially easier. Reported and recorded in the
    # manifest, so a corpus built through a decode regression is identifiable afterwards.
    n_failed = len(_PRIVATE_DECODE_FAILURES)
    if n_failed:
        log(f"WARNING: {n_failed} problem(s) lost their PRIVATE tests to a decode failure and "
            f"kept only public tests — those problems are easier than the corpus claims. "
            f"First: {_PRIVATE_DECODE_FAILURES[0]}")

    m = core.manifest(
        outdir,
        counts={"train": len(train), "val": len(val),
                "dropped": dropped, "val_by_difficulty": counts,
                "private_test_decode_failures": n_failed},
        constants={"val_date_cutoff": VAL_DATE_CUTOFF,
                   "train_max_test_bytes": TRAIN_MAX_TEST_BYTES,
                   "val_max_test_bytes": VAL_MAX_TEST_BYTES},
    )
    log("fingerprint of this build — paste into EXPECTED_MD5 / EXPECTED_BYTES:")
    for name, f in sorted(m["files"].items()):
        log(f'    "{name}": {f["bytes"]},  # md5 {f["md5"]}')
    with open(out("MANIFEST.json"), "w") as f:
        json.dump(m, f, indent=2)
    log(f"wrote MANIFEST.json ({len(m['files'])} files)")
    return m


SPEC = register(DatasetSpec(
        card="crusoe/livecodebench-v6.md",
    name=NAME,
    load=load,
    convert=convert,
    build=build,
    expected_bytes=EXPECTED_BYTES,
    expected_md5=EXPECTED_MD5,
    optional_bytes=OPTIONAL_BYTES,
    optional_md5=OPTIONAL_MD5,
))
