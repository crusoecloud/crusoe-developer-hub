"""GSM8K — grade-school math word problems, graded on the final number.

THE FIRST PINNED SOURCE IN THIS PACKAGE. `apps_taco`, `lcb_v6` and `if_multi` all load with
no `revision=` and carry that as stated debt; `openai/gsm8k` is a frozen two-file parquet
release, so this one passes `revision=REVISION` and the corpus is reproducible by
construction rather than only detectably-drifted. The fingerprint below is still recorded and
still checked — a pin and a hash answer different questions ("did upstream move" vs "is this
build the same build") — but here they agree by design.

Three files from one upstream set:

    gsm8k_train.jsonl        the `train` split, md5(question) % 64 != 0
    gsm8k_val_indist.jsonl   the same split,   md5(question) % 64 == 0
    gsm8k_test.jsonl         the `test` split, untouched (1,319 rows)

The train/val split is by md5 of the question, the same rule `if_multi` and the code builders
use, so a question lands on exactly one side regardless of upstream ordering.

ONE GRADER, UNLIKE IFBENCH. Every row here is scored by the same function
(`scoring/gsm8k.py`), so there is no per-row registry field and no way to mis-route a row.
What the label carries instead is the ANSWER, extracted from the reference solution's own
`#### ` marker AT BUILD TIME — extracting it at grade time would run the parser twice and let
the two copies disagree.

NO SYSTEM PROMPT, and an EXPLICIT format instruction instead. The code datasets share
`schema.SYSTEM_PROMPT` (reply only in a Python code block), which is wrong here for the same
reason it is wrong for if_multi. But unlike instruction-following, this task's grader needs a
marker to read, so the format request is appended to the USER turn: it is part of the
question being asked, it survives any chat template, and it is visible in the row rather than
hidden in a driver default.

NOTE THE TWO MARKERS, WHICH ARE NOT THE SAME MARKER. Upstream's reference solutions end with
`#### <answer>`, which is what `final_answer` parses. What the MODEL is asked for is
`\\boxed{}`, which is what the reward reads. Asking the model for `####` instead would work
equally well; what would not work is letting the two drift apart, so both live in this file
and in `scoring/gsm8k.py`, and the dataset test asserts the prompt asks for the marker the
grader reads.

NO DIFFICULTY. GSM8K ships none and none can be inferred, so the rows omit the three
difficulty fields rather than pad them "unknown" — see schema.make_row.
"""

import hashlib
import json
import os
import re

from .. import core
from ..registry import DatasetSpec, register
from ..schema import make_row

NAME = "gsm8k"
HF_REPO = "openai/gsm8k"
HF_CONFIG = "main"
#: PINNED. The dataset repo's commit, so a rebuild cannot silently land on different rows.
REVISION = "740312add88f781978c0658806c59bc2815b9866"

#: Appended to every question. `scoring/gsm8k.py` reads the last `\boxed{}` and nothing else,
#: so a row that did not ask for it would score 0 for a model that answered correctly in
#: prose — the format IS part of the task here.
ANSWER_INSTRUCTION = (
    "Reason step by step, then give the final number, with no units, inside \\boxed{}.")

#: Default modulus for the in-distribution held-out slice (1/64 of train).
VAL_HASH_MOD = 64
#: Cap on rows kept from that slice. The whole slice is 110 rows, so this never bites at the
#: default; it is here so the file has a stated size rather than an emergent one. Lower it
#: and `--check` fails against the recorded fingerprint, by design — a different slice is a
#: different corpus.
VAL_MAX = 256

#: GSM8K's reference solutions end with `#### <answer>`; everything before it is the
#: rationale, with `<<8*3=24>>` calculator annotations we do not keep.
_REF_ANSWER = re.compile(r"####\s*(.+?)\s*$", re.MULTILINE)

# RECORDED FROM A BUILD RUN, and re-verified by `--check` against a fresh
# build. With REVISION pinned above, a mismatch means THIS BUILD changed — this module, the
# prompt suffix, the split rule — not that upstream moved.
EXPECTED_MD5 = {
    "gsm8k_train.jsonl": "a9fd8a158ef37c415e6dfa662a0ee59c",
    "gsm8k_val_indist.jsonl": "f248815e1136777535729d0ae7169167",
    "gsm8k_test.jsonl": "6a70864d9510e80e1263a5329975e415",
}
EXPECTED_BYTES = {
    "gsm8k_train.jsonl": 3_113_778,      # 7,363 rows
    "gsm8k_val_indist.jsonl": 46_895,    #   110 rows (the WHOLE md5 slice — VAL_MAX never bites)
    "gsm8k_test.jsonl": 564_919,         # 1,319 rows (the upstream test split, untouched)
}


def in_val(question, mod=VAL_HASH_MOD):
    """Whether a question belongs to the in-distribution held-out slice."""
    return bool(mod) and int(hashlib.md5(question.encode()).hexdigest(), 16) % mod == 0


def load(which="train"):
    """RAW upstream records for one split, in upstream order. Pinned to REVISION."""
    from datasets import load_dataset
    return list(load_dataset(HF_REPO, HF_CONFIG, split=which, revision=REVISION))


def final_answer(solution):
    """The number after the reference solution's `####` marker, or None.

    Separators are stripped here rather than at grade time so the label holds ONE spelling of
    the answer: upstream writes `1,000` and a model writes `1000`, and normalising both ends
    at the same place is what keeps `scoring.gsm8k.equal` a comparison rather than a parser.
    """
    m = _REF_ANSWER.search(solution or "")
    if not m:
        return None
    value = m.group(1).replace(",", "").replace("$", "").strip()
    return value or None


def convert(rec, source=NAME):
    """One upstream record -> one canonical row, or None if unusable."""
    question = (rec.get("question") or "").strip()
    answer = final_answer(rec.get("answer"))
    if not question or answer is None:
        return None
    return make_row(
        input=[{"role": "user", "content": f"{question}\n\n{ANSWER_INSTRUCTION}"}],
        label=json.dumps({"final_answer": answer}, ensure_ascii=False),
        source=source,
    )


def build(outdir, val_hash_mod=VAL_HASH_MOD, val_max=VAL_MAX, log=core.log):
    """Write the three files. No normalisation and no difficulty split: those primitives
    shrink test-case payloads and bucket by difficulty, neither of which this task has."""
    os.makedirs(outdir, exist_ok=True)
    counts = {}

    log("1/2 load+convert train (md5 split -> train / val_indist)")
    train_rows, val_rows, dropped = [], [], 0
    for rec in load("train"):
        row = convert(rec)
        if row is None:
            dropped += 1
            continue
        (val_rows if in_val(rec["question"].strip(), val_hash_mod) else train_rows).append(row)
    if val_max is not None:
        val_rows = val_rows[:val_max]
    counts["gsm8k_train"] = core.write_jsonl(
        os.path.join(outdir, "gsm8k_train.jsonl"), train_rows)
    counts["gsm8k_val_indist"] = core.write_jsonl(
        os.path.join(outdir, "gsm8k_val_indist.jsonl"), val_rows)
    log(f"  wrote {counts['gsm8k_train']} train / {counts['gsm8k_val_indist']} val_indist "
        f"(md5 % {val_hash_mod}), dropped {dropped} unusable")
    if not train_rows or not val_rows:
        raise core.DatasetError(
            f"split produced an empty side (train={len(train_rows)}, val={len(val_rows)}) — "
            f"val_hash_mod={val_hash_mod} is wrong for this corpus size, and training on an "
            "empty file fails much later and less clearly.")

    log("2/2 load+convert the test split")
    rows = [r for r in (convert(rec) for rec in load("test")) if r is not None]
    counts["gsm8k_test"] = core.write_jsonl(os.path.join(outdir, "gsm8k_test.jsonl"), rows)
    log(f"  wrote {len(rows)} -> gsm8k_test.jsonl")

    m = core.manifest(outdir, counts=counts)
    log("fingerprint of this build — paste into EXPECTED_MD5 / EXPECTED_BYTES:")
    for name, f in sorted(m["files"].items()):
        log(f'    "{name}": {f["bytes"]},  # md5 {f["md5"]}')
    return m


SPEC = register(DatasetSpec(
    name=NAME,
    load=load,
    convert=convert,
    build=build,
    card="crusoe/gsm8k.md",
    expected_bytes=EXPECTED_BYTES,
    expected_md5=EXPECTED_MD5,
))
