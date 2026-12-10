"""guess_number — the multiplayer_rl warm-up task, as a fingerprinted corpus.

WHAT THIS IS, AND WHAT IT IS NOT. The EPISODE is multi-turn: the model guesses, the
environment answers "Too high" / "Too low", and the episode ends on a correct guess or at
turn 10. That loop belongs to the upstream environment trainer (the `guess_number` game in
`_upstream.GAMES`), which
`python -m crusoe.post_training_cookbook.training --config qwen3.5-4b_guess-number_e01` hands to (the
recipe's `multi_turn:` section). It is NOT reproduced here: the single-turn loop samples ONE turn per row.

What IS a corpus is the set of TARGET NUMBERS and the train/test split over them, because
upstream draws them deterministically:

    rng = random.Random(0)
    shuffled = rng.sample(range(0, 1024), 1024)
    cut = int(1024 * 0.9)
    train, test = shuffled[:cut], shuffled[cut:]

That is `GuessNumberDatasetBuilder._get_train_and_test_numbers` at `train_fraction=0.9`, the
value the shipped recipes use. Writing it down here is what makes the split CHECKABLE: the
upstream builder regenerates it in-process on every run, so "the same data" was previously a
property of a library version nobody pinned. `--check` turns it into an md5.

THE FINGERPRINT BELOW IS EXACT AND OFFLINE. This source touches no network and no hub — the
corpus is a seeded shuffle of `range(1024)` — so a mismatch means the upstream split rule
changed under us, which is precisely the event worth failing on. That also makes it the one
dataset here whose baseline was recorded by running this module rather than inherited.

NO DIFFICULTY. A target number has none; the rows omit the three difficulty fields rather
than pad them with "unknown", which would sort as a real bucket. See schema.make_row.
"""

import json
import os
import random

from .. import core
from ..registry import DatasetSpec, register
from ..schema import make_row

NAME = "guess_number"

#: Upstream's `_UPPER_BOUND`. The search space is range(0, 1024), so 10 turns is exactly
#: log2(1024) — a perfect binary search wins with nothing to spare, which is what makes the
#: task a clean read on whether the policy searches rather than guesses.
UPPER_BOUND = 1024
LOWER_BOUND = 0
#: Upstream's `MAX_TURNS`, carried so the docs and the runner quote one number.
MAX_TURNS = 10
#: `random.Random(0)`, fixed upstream. Not a knob: changing it changes the split.
SHUFFLE_SEED = 0
#: `GuessNumberDatasetBuilder.train_fraction`, whose default is 0.9 and which every run of
#: record left alone.
TRAIN_FRACTION = 0.9

#: The system prompt upstream renders. Reproduced so the corpus is self-describing and the
#: row carries the same instruction the episode will, but note the DRIVER is upstream's:
#: this string documents the task, it does not configure it.
SYSTEM_PROMPT = (
    f"Your job is to guess a integer between {LOWER_BOUND} and {UPPER_BOUND}. You can output "
    "your guess with the format Guess: <guess> (without the angle brackets), and say nothing "
    "else. Then we will tell you whether you guess is too high, too low, or correct."
)

# RECORDED BY RUNNING THIS MODULE. Offline and deterministic, so this is a real
# baseline rather than a placeholder — see the module note.
EXPECTED_MD5 = {
    "guess_number_train.jsonl": "a3d3754789a9a30758f7cd2a40b5940f",
    "guess_number_test.jsonl": "97e8e71d2c82b048ebc915df56e2d20b",
}
EXPECTED_BYTES = {
    "guess_number_train.jsonl": 376_615,   # 921 rows (int(1024 * 0.9))
    "guess_number_test.jsonl": 42_115,     # 103 rows (the remainder)
}


def _label(target):
    """The guess_number label: the target and the bounds it must lie inside. Bounds travel IN
    the row because a target alone cannot be validated — see schema._validate_label."""
    return json.dumps({"guess_number_target": int(target),
                       "lower_bound": LOWER_BOUND, "upper_bound": UPPER_BOUND},
                      ensure_ascii=False)


def split_numbers(upper_bound=UPPER_BOUND, seed=SHUFFLE_SEED, train_fraction=TRAIN_FRACTION):
    """(train, test) target numbers, byte-for-byte upstream's rule.

    Kept as its own function so a test can assert it against the upstream builder directly
    rather than against a file this module wrote.
    """
    rng = random.Random(seed)
    # `sample`, NOT `shuffle`. They are different algorithms and give DIFFERENT orderings for
    # the same seed (verified: shuffle yields 782, 399, 921, ... where sample yields 788, 776,
    # 911, ...). Upstream is `rng.sample(range(0, _UPPER_BOUND), _UPPER_BOUND)`, so a port that
    # reached for the more obvious `shuffle` would silently train and test on a DIFFERENT split
    # from upstream's while reproducing its row counts exactly.
    shuffled = rng.sample(range(0, upper_bound), upper_bound)
    cut = int(upper_bound * train_fraction)
    return shuffled[:cut], shuffled[cut:]


def load(which="train"):
    """RAW records for one split: the target numbers, in upstream order."""
    train, test = split_numbers()
    return [{"target": n} for n in (train if which == "train" else test)]


def convert(rec, source=NAME):
    """One raw record -> one canonical row, or None if unusable. Pure."""
    target = rec.get("target")
    if not isinstance(target, int) or isinstance(target, bool):
        return None
    if not LOWER_BOUND <= target < UPPER_BOUND:
        return None
    return make_row(
        # SYSTEM TURN ONLY. Upstream's `initial_observation` renders
        # `[system_prompt] + self.turns` with `turns` still empty, so the model's first
        # observation carries no user message. Inventing a "Make your first guess." turn here
        # would change the prompt the policy is trained against.
        input=[{"role": "system", "content": SYSTEM_PROMPT}],
        label=_label(target),
        source=source,
        max_turns=MAX_TURNS,
    )


def build(outdir, upper_bound=UPPER_BOUND, seed=SHUFFLE_SEED,
          train_fraction=TRAIN_FRACTION, log=core.log):
    """Write both files. No normalisation and no difficulty split: those primitives shrink
    test-case payloads and bucket by difficulty, neither of which this task has."""
    os.makedirs(outdir, exist_ok=True)
    train, test = split_numbers(upper_bound, seed, train_fraction)
    if not train or not test:
        raise core.DatasetError(
            f"split produced an empty side (train={len(train)}, test={len(test)}) — "
            f"train_fraction={train_fraction} is wrong for upper_bound={upper_bound}, and "
            "training on an empty file fails much later and less clearly.")

    counts = {}
    for name, nums in (("guess_number_train", train), ("guess_number_test", test)):
        rows = [r for r in (convert({"target": n}) for n in nums) if r is not None]
        counts[name] = core.write_jsonl(os.path.join(outdir, f"{name}.jsonl"), rows)
        log(f"  wrote {counts[name]} -> {name}.jsonl")

    m = core.manifest(outdir, counts=counts,
                      constants={"upper_bound": upper_bound, "seed": seed,
                                 "train_fraction": train_fraction, "max_turns": MAX_TURNS})
    log("fingerprint of this build — paste into EXPECTED_MD5 / EXPECTED_BYTES:")
    for name, f in sorted(m["files"].items()):
        log(f'    "{name}": {f["bytes"]},  # md5 {f["md5"]}')
    return m


SPEC = register(DatasetSpec(
    name=NAME,
    load=load,
    convert=convert,
    build=build,
    card="crusoe/guess-number.md",
    expected_bytes=EXPECTED_BYTES,
    expected_md5=EXPECTED_MD5,
))
