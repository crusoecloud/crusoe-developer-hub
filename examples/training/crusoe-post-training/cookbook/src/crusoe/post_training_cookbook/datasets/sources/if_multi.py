"""Instruction following — the IFEval/IFBench family. The first non-code dataset here.

Four files from three upstream sets. Training rows come from IF_multi_constraints_upto5 and
carry IFEvalG constraint ids; both eval sets carry ids the `ifbench` package defines. WHICH
registry grades a row travels IN the row's label, because getting it wrong is silent: an
unknown id scores False and the reward is all(...), so a mismatched registry makes rows
unsatisfiable by any output rather than raising. Measured on 3,000 training rows: IFEvalG
covers 100%, `ifbench` covers 19.2%.

    if_train.jsonl        IF_multi_constraints_upto5, md5(prompt) % 64 != 0   -> ifevalg
    if_val_indist.jsonl   the same corpus, md5(prompt) % 64 == 0              -> ifevalg
    ifbench_test.jsonl    IFBench_test  (300 prompts, 58 constraint ids)       -> ifbench
    ifeval.jsonl          IFEval        (541 prompts)                          -> ifbench

The train/val split is by md5 of the prompt, not by position, so a prompt lands in exactly
one side regardless of upstream ordering — the same rule the code builder uses.

NO SYSTEM PROMPT, deliberately. The code datasets share schema.SYSTEM_PROMPT so their
prompts template identically; applying it here would instruct a model to answer only in a
Python code block, which is the opposite of the task. The user turn is the raw prompt.

NO DIFFICULTY. These problems have no upstream difficulty and none can be inferred, so the
rows omit the three difficulty fields rather than pad them with "unknown" — see
schema.make_row.

THE GRADERS ARE NOT IMPORTED HERE, DELIBERATELY. This module writes a registry NAME into the
label and nothing more; `scoring/ifeval.py` is what resolves that name to checkers, from the
vendored `crusoe.post_training_cookbook.scoring.ifevalg` or from the separately installed `ifbench`. So a
corpus can be built with neither grader installed (the `ifeval` extra is a scoring-time
dependency, not a build-time one), and this file stays pure enough to unit-test without
them — see tests/test_datasets_if_multi.py, which skips only the one end-to-end grading test.
"""

import ast
import hashlib
import json
import os

from .. import core
from ..registry import DatasetSpec, register
from ..schema import make_row

NAME = "if_multi"
HF_TRAIN = "allenai/IF_multi_constraints_upto5"
HF_EVAL = {"ifbench": "allenai/IFBench_test", "ifeval": "google/IFEval"}

#: Default modulus for the in-distribution held-out slice (1/64 of train).
VAL_HASH_MOD = 64
#: Rows kept from that slice. The full slice is 1,449; the IFBench recipes measure
#: in-distribution on the FIRST 256 of it, because the retired CLI was invoked with
#: `--max-examples 256`. Kept as the default so a rebuild reproduces those numbers rather
#: than silently scoring a different, larger set — the recipe caps eval at 541 prompts, so
#: an uncapped 1,449-row file would feed the first 541 and move the metric with nothing
#: signalling it. Pass `val_max=None` for the whole slice; that is a different corpus and
#: `--check` will fail against the recorded fingerprint, by design.
VAL_MAX = 256

# UNPINNED, and it matters. None of these pull with `revision=`, so upstream can move under
# us with nothing signalling it. That is the same debt the code sources carry, and these
# fingerprints are the mitigation: `--check` turns "the same data" into a checkable claim
# instead of a filename convention.
#
# RECORDED FROM A BUILD RUN, not inherited from the predecessor. All four
# files came out byte-identical to the corpus the IFBench recipes were tuned on (built by
# the retired `dataset_builder build-if`), which is what makes this a verified port rather
# than a rewrite that merely looks right.
EXPECTED_MD5 = {
    "if_train.jsonl": "1ea85cf394745c339904f9b3300c6e38",
    "if_val_indist.jsonl": "f92b18c2fd407deb1c00831f15068da3",
    "ifbench_test.jsonl": "07934b6f77812dfc6559c781a5c63ef9",
    "ifeval.jsonl": "e4373c460e8e3788542c090017fab18e",
}
EXPECTED_BYTES = {
    "if_train.jsonl": 252_927_122,      # 93,924 rows
    "if_val_indist.jsonl": 718_931,     #    256 rows (first of the 1,449-row md5 slice)
    "ifbench_test.jsonl": 590_461,      #    300 rows
    "ifeval.jsonl": 850_290,            #    541 rows
}


def _label(instruction_ids, kwargs_list, prompt, registry):
    """The IF label: which constraints, their arguments, the prompt they judge, and which
    checker set defines the ids. `kwargs` is padded to the id count because the checkers zip
    the two strictly."""
    kwargs_list = [dict(k) if k else {} for k in (kwargs_list or [])]
    kwargs_list += [{}] * (len(instruction_ids) - len(kwargs_list))
    return json.dumps({"instruction_ids": list(instruction_ids), "kwargs": kwargs_list,
                       "prompt": prompt, "registry": registry}, ensure_ascii=False)


def in_val(prompt, mod=VAL_HASH_MOD):
    """Whether a prompt belongs to the in-distribution held-out slice."""
    return bool(mod) and int(hashlib.md5(prompt.encode()).hexdigest(), 16) % mod == 0


def load(which="train"):
    """RAW upstream records for one set, in upstream order."""
    from datasets import load_dataset
    repo = HF_TRAIN if which == "train" else HF_EVAL[which]
    return list(load_dataset(repo, split="train"))


def convert(rec, source=NAME):
    """One upstream record -> one canonical row, or None if unusable.

    Handles both shapes so it stays pure and unit-testable: the train corpus carries
    `messages` + `ground_truth` (constraints nested per group), the eval sets carry a flat
    `prompt` + `instruction_id_list`.

    `source` names WHICH set the row came from and is written into the row. It defaults to
    the train corpus so the DatasetSpec's one-argument `convert` stays usable; `build` passes
    "ifbench" / "ifeval" for the eval sets, which is what the recorded corpus carries. Getting
    this wrong is not cosmetic: `source` is in the row, so it changes the bytes and therefore
    the fingerprint.
    """
    if "instruction_id_list" in rec:                      # IFBench_test / IFEval
        prompt = rec.get("prompt") or ""
        ids = list(rec.get("instruction_id_list") or [])
        if not ids or not prompt:
            return None
        return make_row(
            input=[{"role": "user", "content": prompt}],
            label=_label(ids, rec.get("kwargs"), prompt, "ifbench"),
            source=source,
            n_constraints=len(ids),
        )

    # IF_multi_constraints_upto5: constraints are nested per group
    messages = rec.get("messages") or []
    prompt = messages[0]["content"] if messages else ""
    gt = rec.get("ground_truth")
    if isinstance(gt, str):
        try:
            gt = ast.literal_eval(gt)
        except (ValueError, SyntaxError):
            return None
    ids = [i for g in (gt or []) for i in g["instruction_id"]]
    kws = [k for g in (gt or []) for k in g["kwargs"]]
    if not ids or not prompt:
        return None
    return make_row(
        input=[{"role": "user", "content": prompt}],
        label=_label(ids, kws, prompt, "ifevalg"),
        source=source,
        n_constraints=len(ids),
    )


def build(outdir, val_hash_mod=VAL_HASH_MOD, val_max=VAL_MAX, log=core.log):
    """Write the four files. No normalisation and no difficulty split: those primitives
    shrink test-case payloads and bucket by difficulty, neither of which this task has."""
    os.makedirs(outdir, exist_ok=True)
    counts = {}

    log("1/2 load+convert train (md5 split -> train / val_indist)")
    train_rows, val_rows = [], []
    for rec in load("train"):
        row = convert(rec)
        if row is None:
            continue
        prompt = row["input"][0]["content"]
        (val_rows if in_val(prompt, val_hash_mod) else train_rows).append(row)
    if val_max is not None:
        val_rows = val_rows[:val_max]
    counts["if_train"] = core.write_jsonl(os.path.join(outdir, "if_train.jsonl"), train_rows)
    counts["if_val_indist"] = core.write_jsonl(
        os.path.join(outdir, "if_val_indist.jsonl"), val_rows)
    log(f"  wrote {counts['if_train']} train / {counts['if_val_indist']} val_indist "
        f"(md5 % {val_hash_mod}"
        f"{f', first {val_max} of the slice' if val_max is not None else ', whole slice'})")
    if not train_rows or not val_rows:
        raise core.DatasetError(
            f"split produced an empty side (train={len(train_rows)}, val={len(val_rows)}) — "
            f"val_hash_mod={val_hash_mod} is wrong for this corpus size, and training on an "
            "empty file fails much later and less clearly.")

    log("2/2 load+convert the two eval sets")
    for which, fname in (("ifbench", "ifbench_test.jsonl"), ("ifeval", "ifeval.jsonl")):
        rows = [r for r in (convert(rec, source=which) for rec in load(which)) if r is not None]
        counts[fname[:-6]] = core.write_jsonl(os.path.join(outdir, fname), rows)
        log(f"  wrote {len(rows)} -> {fname}")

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
    card="crusoe/ifbench.md",
    expected_bytes=EXPECTED_BYTES,
    expected_md5=EXPECTED_MD5,
))
