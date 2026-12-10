"""crusoe.post_training_cookbook.datasets — build the CRUSOE-lane RL code datasets.

THIS IS ONE LANE'S BUILDER, NOT THE REPO'S DATASET INDEX
--------------------------------------------------------
Everything registered here is a corpus **we** build: we fetch the upstream records, apply our
own dedupe, difficulty mapping and split, write jsonl, and pin the result with a fingerprint.
That is what makes `--check` meaningful.

So `available()` answers "what do we build", not "what does this repo train on". For the
second question read the recipes under `client_configs/`.

Four verbs, one row schema:

    import crusoe.post_training_cookbook.datasets as ds

    ds.available()      # ['apps', 'gsm8k', 'humaneval', 'if_multi', 'lcb_v6', 'taco']
    recs = ds.load("lcb_v6")            # raw upstream records
    row  = ds.convert("lcb_v6", recs[0])# raw -> canonical row (schema.py)
    lbl, before, after = ds.normalize(row["label"], ceiling=100_000)
    ds.build("lcb_v6", "./datasets/lcb_v6")
    ds.check("lcb_v6", "./datasets/lcb_v6").ok

`normalize` takes a label rather than a dataset name because it operates on the canonical
schema, so it is the same operation for every dataset.
"""

from . import sources  # noqa: F401  (registers the built-in datasets on import)
from .core import (
    CheckResult,
    DatasetError,
    NormalizeStats,
    format_stats,
    log,
    manifest,
    md5_file,
    normalize_file,
    normalize_label,
    read_jsonl,
    split_by_difficulty,
    stats,
    verify,
    write_jsonl,
)
from .registry import DatasetSpec, available, get, register
from .schema import (
    DIFFICULTY_BUCKETS,
    DIFFICULTY_LEVEL,
    SYSTEM_PROMPT,
    build_messages,
    make_row,
    validate_row,
)

__all__ = [
    "load", "convert", "normalize", "check", "build", "stats",
    "available", "get", "register", "DatasetSpec",
    "normalize_label", "normalize_file", "split_by_difficulty", "log",
    "read_jsonl", "write_jsonl", "md5_file", "manifest", "verify", "format_stats",
    "make_row", "validate_row", "build_messages", "SYSTEM_PROMPT",
    "DIFFICULTY_BUCKETS", "DIFFICULTY_LEVEL",
    "DatasetError", "CheckResult", "NormalizeStats",
]


def load(name, **kw):
    """Fetch a dataset's raw upstream records. Touches the network / shard cache."""
    return get(name).load(**kw)


def convert(name, record):
    """Map one raw record to the canonical row schema. Pure — no io."""
    return get(name).convert(record)


def normalize(label, ceiling):
    """Trim a label to tests at or under `ceiling` bytes. See core.normalize_label."""
    return normalize_label(label, ceiling)


def build(name, outdir, **kw):
    """Run a dataset's full build recipe. Raises if the dataset has no build.

    An option a dataset does not take is refused by name rather than by TypeError: the CLI
    offers `--train-difficulties` and `--eval-all`, but each is meaningful for only some of
    the registered datasets, and `build() got an unexpected keyword argument` tells the caller
    nothing about which datasets DO take it.
    """
    import inspect

    spec = get(name)
    if spec.build is None:
        raise NotImplementedError(
            f"dataset {name!r} registers load/convert but no build recipe")
    signature = inspect.signature(spec.build)
    if not any(param.kind is inspect.Parameter.VAR_KEYWORD
               for param in signature.parameters.values()):
        unknown = sorted(set(kw) - set(signature.parameters))
        if unknown:
            raise DatasetError(
                f"dataset {name!r} does not take {', '.join(unknown)}. Its build accepts: "
                f"{', '.join(k for k in signature.parameters if k != 'outdir')}")
    return spec.build(outdir, **kw)


def _built_split(outdir):
    """The train bands a build recorded in its own MANIFEST.json, if it recorded any."""
    import json
    import os

    path = os.path.join(outdir, "MANIFEST.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            bands = (json.load(f).get("constants") or {}).get("train_difficulties")
    except (OSError, ValueError):
        return None
    return tuple(bands) if bands else None


def check(name, outdir, train_difficulties=None):
    """Verify an existing build against the fingerprint recorded FOR ITS OWN SPLIT.

    A corpus built with non-default bands is a different corpus, and checking it against the
    default's baseline would report a mismatch that is not a defect. So the split is taken
    from the build's own MANIFEST.json unless the caller names it, and the source module is
    asked for the matching fingerprint. A split nobody has recorded yields an empty baseline,
    which `verify` reports as `baseline_missing` — never as a pass.
    """
    import sys as _sys

    spec = get(name)
    expected_bytes, expected_md5 = spec.expected_bytes, spec.expected_md5
    split = train_difficulties or _built_split(outdir)
    if split is not None and spec.build is not None:
        module = _sys.modules.get(spec.build.__module__)
        if (resolve := getattr(module, "fingerprint_for", None)) is not None:
            recorded = resolve(split)
            expected_bytes = recorded.get("bytes", {})
            expected_md5 = recorded.get("md5", {})
    return verify(outdir, expected_bytes, expected_md5,
                  spec.optional_bytes, spec.optional_md5)
