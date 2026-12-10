"""APPS and TACO — the other two code datasets this repo trains on.

Same four verbs as LCB, same row schema, same fingerprinted build. What differs is only
what is true of these datasets:

  * Two sources, one pool. APPS and TACO overlap heavily, so dedup runs across both, not
    per source. A question is claimed by the first GRADABLE copy, and the difficulty
    filter is applied to that canonical row afterwards — so a broken copy cannot shadow a
    good one, while a merely out-of-scope copy still wins, since scope is not a data
    quality problem. Filtering after dedup is what gives a problem exactly one difficulty
    regardless of how the filter is set.
  * The split is a hash of the question, not a date: md5(question) % 10 == 0 is val.
    Deterministic and independent of upstream's own train/test arrangement.
  * No test trimming — APPS/TACO tests are small, so labels pass through unchanged.

Sources resolve as $APPS_DIR/$TACO_DIR, then the HF cache, then the legacy paths data.py
hardcodes, so nothing here needs a specific machine layout.
"""

import contextlib
import glob
import hashlib
import json
import os
import sys

from .. import core
from ..registry import DatasetSpec, register
from ..schema import build_messages, make_row

APPS, TACO = "apps", "taco"


@contextlib.contextmanager
def _int_digits_lifted():
    """Lift the int<->str digit cap for the enclosed parse only, then restore it.

    CPython 3.11+ refuses to parse an integer literal over 4300 digits (CVE-2020-10735).
    Some APPS/TACO problems are big-integer problems whose expected outputs run to five
    figures of digits, so `json.loads` on those rows raises and the whole build dies:

        ValueError: Exceeds the limit (4300 digits) for integer string conversion: 9131 digits

    Scoped rather than global on purpose: scoring/sandbox.py notes that a process-wide
    `sys.set_int_max_str_digits(0)` was removed because it disabled the DoS guard in every
    process that imported scoring/ — the driver included. Untrusted model output is parsed
    elsewhere under that guard; only this dataset parse is lifted, and only here.
    """
    prev = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(0)          # 0 == no limit
    try:
        yield
    finally:
        sys.set_int_max_str_digits(prev)


# APPS "introductory/interview/competition" and TACO "EASY..VERY_HARD" normalise into the
# shared easy/mid/hard/unknown buckets. MEDIUM_HARD sits with mid rather than being lumped
# into hard with VERY_HARD; UNKNOWN_DIFFICULTY gets its own bucket instead of being dropped.
DIFF_MAP = {
    "introductory": "easy",
    "interview":    "mid",
    "competition":  "hard",
    "EASY":               "easy",
    "MEDIUM":             "mid",
    "MEDIUM_HARD":        "mid",
    "HARD":               "hard",
    "VERY_HARD":          "hard",
    "UNKNOWN_DIFFICULTY": "unknown",
}

VAL_HASH_MOD = 10          # ~10 % val: problems where int(md5(question), 16) % 10 == 0

def _hf_snapshot(repo):
    """Path to a local HF snapshot, downloading only if it is not already cached."""
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, repo_type="dataset")


def apps_dir():
    d = os.environ.get("APPS_DIR")
    if d:
        return d
    return _hf_snapshot("codeparrot/apps")


def taco_dir():
    d = os.environ.get("TACO_DIR")
    if d:
        return d
    return os.path.join(_hf_snapshot("BAAI/TACO"), "ALL")


def val_bucket(question):
    """True if this problem belongs to val. Deterministic, content-addressed, ~10 %."""
    return int(hashlib.md5(question.encode()).hexdigest(), 16) % VAL_HASH_MOD == 0


def normalize_difficulty(raw):
    return DIFF_MAP.get(raw, "unknown")


def _usable(io):
    return io not in ("", "{}", None)


# ── load ───────────────────────────────────────────────────────────────────────

def load_apps(dirpath=None):
    """Raw APPS records from BOTH official splits, in file order.

    Both splits are read because we reassign train/val ourselves; upstream's arrangement
    is irrelevant and mixing the two is what makes the hash split cover everything.
    """
    d = dirpath or apps_dir()
    for name in ("train.jsonl", "test.jsonl"):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for line in f:
                if line.strip():
                    with _int_digits_lifted():
                        yield json.loads(line)


def load_taco(dirpath=None):
    """Raw TACO records from both official splits, in sorted file order."""
    import pandas as pd

    d = dirpath or taco_dir()
    files = sorted(glob.glob(os.path.join(d, "train-*.parquet"))) + \
        sorted(glob.glob(os.path.join(d, "test-*.parquet")))
    if not files:
        raise core.DatasetError(f"no TACO parquet files under {d}")
    for pf in files:
        df = pd.read_parquet(pf, columns=["question", "input_output", "difficulty",
                                          "starter_code"])
        yield from df.to_dict("records")


def load(source, dirpath=None):
    return load_apps(dirpath) if source == APPS else load_taco(dirpath)


# ── convert ────────────────────────────────────────────────────────────────────

def convert(rec, source):
    """One raw APPS/TACO record -> one canonical row (or None if unusable).

    Pure: no filesystem, no network. That is what makes it unit-testable, and it is the
    only half of a dataset plug-in with interesting logic in it.
    """
    io = rec.get("input_output")
    if not _usable(io):
        return None                      # no tests -> unscoreable
    raw = rec.get("difficulty", "") or ""
    return make_row(
        input=build_messages(str(rec.get("question", "")), rec.get("starter_code")),
        label=io,
        source=source,
        difficulty=normalize_difficulty(raw),
        difficulty_raw=raw,
    )


# ── build ──────────────────────────────────────────────────────────────────────

def gradable(label):
    """True if reward.py can build at least one test from this label.

    Not the same as "the label has tests": parse_test_cases drops function-call tests
    whose args contain empty sub-lists (they make model code raise IndexError). When every
    test in a problem is dropped it reaches the grader with nothing to run and can never
    be solved, so it would train as permanent zero reward.

    Asked of the grader rather than of the data, because only the grader knows which tests
    it will reject.
    """
    with _int_digits_lifted():
        io = json.loads(label)
    # Ask THIS repo's grader, which owns the same empty-sub-list rule
    # (scoring/reward.py:_has_empty_sublist). The upstream version imported a top-level
    # `reward` module and fell back to a naive emptiness check when it was absent — and that
    # fallback KEEPS problems every one of whose tests the grader will reject, so they train
    # at permanent zero reward. There is no fallback here: if the grader cannot be imported
    # the build should fail loudly rather than quietly admit unsolvable rows.
    from crusoe.post_training_cookbook.scoring.reward import parse_test_cases
    return bool(parse_test_cases(io, max_cases=10 ** 7))


# What each side of the split may contain, matching what the recipes' eval sets expect.
# `unknown` appears in neither. Widening TRAIN_DIFFICULTIES changes what every future run
# trains on and makes its numbers incomparable to earlier ones — an experiment, not a
# default.
# THE DEFAULT SPLIT: train on all three bands, and keep all three in val. This is the
# `apps-taco-v2` shape, the one the shipped apps/taco recipes are tuned on; the previous
# default (train easy+mid, `hard` val-only) made those recipes' numbers unreproducible by
# the default build, which is the wrong trade. `hard` stays in val too, so
# the per-band val columns the model x dataset cards report are unchanged.
TRAIN_DIFFICULTIES = ("easy", "mid", "hard")
VAL_DIFFICULTIES = ("easy", "mid", "hard")


def build(outdir, log=core.log, apps_dirpath=None, taco_dirpath=None,
          train_difficulties=TRAIN_DIFFICULTIES, val_difficulties=VAL_DIFFICULTIES):
    """load -> dedup across the pool -> convert -> drop ungradable -> hash split -> partition.

    One pass over both datasets. Dedup is global rather than per source, so a problem that
    appears in both APPS and TACO is kept once, from whichever source is read first.

    Writes what the recipes expect: apps_taco_train.jsonl, apps_taco_val.jsonl,
    and apps_taco_val_{easy,mid,hard}.jsonl — a partition of the pooled val file, written
    verbatim and proved to re-merge, so the per-level files and the pooled one cannot
    disagree. Use the levels OR the pooled file, never both.
    """
    os.makedirs(outdir, exist_ok=True)
    def out(n):
        return os.path.join(outdir, n)

    seen = set()
    train, val = [], []
    counts = {}
    for source in (APPS, TACO):
        kept = dup = unusable = ungradable = filtered = 0
        dirpath = apps_dirpath if source == APPS else taco_dirpath
        log(f"1/2 load+convert {source}")
        for rec in load(source, dirpath):
            q = str(rec.get("question", ""))
            if q in seen:
                dup += 1
                continue
            row = convert(rec, source)
            if row is None:
                unusable += 1
                continue
            if not gradable(row["label"]):
                ungradable += 1
                continue             # unclaimed: a good copy in the other source can win
            seen.add(q)
            if val_bucket(q):
                if row["difficulty"] in val_difficulties:
                    val.append(row)
                    kept += 1
                else:
                    filtered += 1
            elif row["difficulty"] in train_difficulties:
                train.append(row)
                kept += 1
            else:
                filtered += 1
        counts[source] = {"kept": kept, "duplicate": dup, "no_tests": unusable,
                          "ungradable": ungradable, "wrong_difficulty": filtered}
        log(f"  {source}: kept={kept} duplicate={dup} no_tests={unusable} "
            f"ungradable={ungradable} wrong_difficulty={filtered}")

    log("2/3 write")
    for rows, name in ((train, "apps_taco_train.jsonl"), (val, "apps_taco_val.jsonl")):
        core.write_jsonl(out(name), rows)
        log(f"  wrote {len(rows):6d} -> {name}")

    log("3/3 partition val by difficulty")
    _, by_level = core.split_by_difficulty(out("apps_taco_val.jsonl"), outdir,
                                           prefix="apps_taco_val",
                                           buckets=tuple(val_difficulties), log=log)

    m = core.manifest(outdir,
                      counts={"train": len(train), "val": len(val),
                              "val_by_difficulty": by_level, "by_source": counts},
                      constants={"val_hash_mod": VAL_HASH_MOD,
                                 "sources": [APPS, TACO],
                                 "train_difficulties": list(train_difficulties),
                                 "val_difficulties": list(val_difficulties)})
    log("fingerprint of this build — paste into EXPECTED_MD5 / EXPECTED_BYTES:")
    for name, f in sorted(m["files"].items()):
        log(f'    "{name}": {f["bytes"]},  # md5 {f["md5"]}')
    with open(out("MANIFEST.json"), "w") as f:
        json.dump(m, f, indent=2)
    return m


# Fingerprints, KEYED BY THE TRAIN BANDS THEY DESCRIBE.
#
# A single EXPECTED_MD5 was a latent trap: the constant described the easy+mid build, so
# changing the default split would have left `--check` silently verifying against a baseline
# for a corpus the builder no longer produces. Keying the fingerprint to the split removes
# that failure mode by construction — a split with no recorded baseline yields `{}`, and
# `core.verify` reports `baseline_missing` rather than passing vacuously.
#
# EARNED HERE, not inherited. Both baselines were REPRODUCED by this code against staged APPS
# and TACO snapshots: the easy+mid build came out byte-identical to the hashes an earlier build
# of this loader had recorded — all five files, same md5 — which is what proves the port did not
# drift. The three-band baseline was recorded from that same run.
FINGERPRINTS: dict[tuple[str, ...], dict[str, dict]] = {
    ("easy", "mid"): {
        "md5": {
            "apps_taco_train.jsonl":    "f0d92b7255d29ea27290f03bbb928e72",
            "apps_taco_val.jsonl":      "d7fcdb6ac9581bac06f723ab8dcb4ef0",
            "apps_taco_val_easy.jsonl": "3b436b3031b61e9641427c64f96b8582",
            "apps_taco_val_mid.jsonl":  "fcde4d132d77cae62b4df6e180925e7a",
            "apps_taco_val_hard.jsonl": "d4aaa32760a0fd28400de76d3d5cc1d4",
        },
        "bytes": {
            "apps_taco_train.jsonl":    2_201_596_393,   # 14,461 problems (easy+mid)
            "apps_taco_val.jsonl":        429_995_896,   #  2,094 problems
            "apps_taco_val_easy.jsonl":   145_232_138,   #    765 problems
            "apps_taco_val_mid.jsonl":    157_102_355,   #    796 problems
            "apps_taco_val_hard.jsonl":   127_661_403,   #    533 problems
        },
    },
    # The CURRENT DEFAULT. Recorded from a build of THIS code against the staged APPS and TACO
    # snapshots — so unlike the easy+mid entry below it, this baseline was earned here rather
    # than inherited. Val is byte-identical to the easy+mid
    # build (the split only moves `hard` into train), which is itself a check: the val side is
    # a property of the hash split, not of the difficulty filter.
    ("easy", "mid", "hard"): {
        "md5": {
            "apps_taco_train.jsonl":    "24560a10b679c7037473ef2b2cbbe20e",
            "apps_taco_val.jsonl":      "d7fcdb6ac9581bac06f723ab8dcb4ef0",
            "apps_taco_val_easy.jsonl": "3b436b3031b61e9641427c64f96b8582",
            "apps_taco_val_mid.jsonl":  "fcde4d132d77cae62b4df6e180925e7a",
            "apps_taco_val_hard.jsonl": "d4aaa32760a0fd28400de76d3d5cc1d4",
        },
        "bytes": {
            "apps_taco_train.jsonl":    2_973_560_524,   # 19,040 problems (easy+mid+hard)
            "apps_taco_val.jsonl":        429_995_896,   #  2,094 problems
            "apps_taco_val_easy.jsonl":   145_232_138,   #    765 problems
            "apps_taco_val_mid.jsonl":    157_102_355,   #    796 problems
            "apps_taco_val_hard.jsonl":   127_661_403,   #    533 problems
        },
    },
}


def fingerprint_for(train_difficulties=TRAIN_DIFFICULTIES) -> dict[str, dict]:
    """The recorded fingerprint for a split, or empty if none has been recorded."""
    return FINGERPRINTS.get(tuple(train_difficulties), {})


EXPECTED_MD5 = fingerprint_for().get("md5", {})
EXPECTED_BYTES = fingerprint_for().get("bytes", {})


#: Each source now has a card of its own, and they say different things: TACO ships
#: per-problem time/memory limits and 202.3 tests/problem, APPS ships neither and 21.2 with
#: documented false positives. Pointing both at the mixture card hid exactly the distinction
#: a reader needs when deciding which rows a hard-band claim may rest on.
_CARDS = {"apps": "crusoe/apps.md", "taco": "crusoe/taco.md"}


def _register(source):
    return register(DatasetSpec(
        card=_CARDS.get(source, "crusoe/apps-taco.md"),
        name=source,
        load=lambda dirpath=None: load(source, dirpath),
        convert=lambda rec: convert(rec, source),
        # One build covers both: dedup and the hash split only mean anything over the
        # combined pool, so either name runs the same build.
        # `build` itself, NOT `lambda outdir, **kw: build(outdir, **kw)`. Both specs share one
    # build — it produces the pooled apps+taco corpus in a single pass, which is why dedup
    # can be global — so the wrapper added nothing except a VAR_KEYWORD parameter, and that
    # made `datasets.build`'s inspect.signature guard skip its check entirely, for the one
    # case the guard was written for. `apps --eval-all` then raised a bare TypeError that
    # __main__'s handler does not catch, instead of the usage error it is meant to be.
    build=build,
        expected_bytes=EXPECTED_BYTES,
        expected_md5=EXPECTED_MD5,
    ))


APPS_SPEC = _register(APPS)
TACO_SPEC = _register(TACO)
