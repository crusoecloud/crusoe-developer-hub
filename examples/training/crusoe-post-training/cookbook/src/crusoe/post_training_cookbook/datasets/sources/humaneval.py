"""HumanEval — 164 held-out problems, used as a fixed eval signal alongside APPS/TACO.

The odd one out, both forced by the benchmark: it has no input/output test cases (grading
runs its own assert program, so the label carries `humaneval_test`/`entry_point`, which
reward.parse_test_cases special-cases and schema.validate_row exempts), and the prompt is
a signature to complete rather than a problem statement, so it skips build_messages.

Never trained on. `build` writes it whole; there is no split.
"""

import json
import os

from .. import core
from ..registry import DatasetSpec, register
from ..schema import SYSTEM_PROMPT, make_row

NAME = "humaneval"
HF_REPO = "openai/openai_humaneval"

# INHERITED, not earned here: these hashes were recorded by an earlier build of this loader,
# not by a build run from this tree. The build path is unchanged and covered by tests, but until
# a build here passes `--check`, read a first-build mismatch as "this port drifted", not
# "upstream moved".
EXPECTED_MD5 = {"humaneval.jsonl": "3cbc984d6c5353ed60ad4ddecace59f7"}
EXPECTED_BYTES = {"humaneval.jsonl": 279_835}   # 164 problems


def load(repo=HF_REPO):
    """The 164 problems, in upstream order."""
    from datasets import load_dataset
    return list(load_dataset(repo)["test"])


def convert(rec):
    """One HumanEval item -> one canonical row. `label` is the assert harness."""
    return make_row(
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Complete the following Python function:\n\n{rec['prompt']}"},
        ],
        label=json.dumps({"humaneval_test": rec["test"], "entry_point": rec["entry_point"]}),
        source=NAME,
        difficulty="easy",
        difficulty_raw=NAME,
    )


def build(outdir, log=core.log):
    """Write humaneval.jsonl. No split: the whole set is the eval."""
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "humaneval.jsonl")

    log("1/1 load+convert humaneval")
    rows = [convert(r) for r in load()]
    n = core.write_jsonl(path, rows)
    log(f"  wrote {n} -> humaneval.jsonl")
    if n != 164:
        raise core.DatasetError(f"expected 164 HumanEval problems, got {n} — upstream moved")

    m = core.manifest(outdir, counts={"humaneval": n})
    log("fingerprint of this build — paste into EXPECTED_MD5 / EXPECTED_BYTES:")
    for name, f in sorted(m["files"].items()):
        log(f'    "{name}": {f["bytes"]},  # md5 {f["md5"]}')
    return m


SPEC = register(DatasetSpec(
        card="crusoe/humaneval.md",
    name=NAME,
    load=load,
    convert=convert,
    build=build,
    expected_bytes=EXPECTED_BYTES,
    expected_md5=EXPECTED_MD5,
))
