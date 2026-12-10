"""Build, verify and describe the RL code datasets.

    python -m crusoe.post_training_cookbook.datasets --list
    python -m crusoe.post_training_cookbook.datasets lcb_v6 --outdir ./datasets/lcb_v6
    python -m crusoe.post_training_cookbook.datasets lcb_v6 --outdir <dir> --check
    python -m crusoe.post_training_cookbook.datasets lcb_v6 --outdir <dir> --stats   # per file
    python -m crusoe.post_training_cookbook.datasets lcb_v6 --outdir <dir> --eval-all

`--check` is the one to wire into CI and into a run's pre-flight: it verifies a built corpus
against the fingerprint recorded in its DatasetSpec, which is what makes "the same data" a
checkable claim rather than a filename convention. A corpus that differs between nodes fails
here instead of silently changing a result.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from . import available, build, check, get, stats
from .core import DatasetError


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m crusoe.post_training_cookbook.datasets",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", nargs="?", help=f"one of: {', '.join(available())}")
    p.add_argument("--outdir", help="where the build lives")
    p.add_argument("--list", action="store_true", help="list registered datasets and exit")
    p.add_argument("--check", action="store_true",
                   help="verify an existing build against its recorded fingerprint")
    p.add_argument("--stats", action="store_true", help="row counts and difficulty spread")
    p.add_argument("--eval-all", action="store_true",
                   help="also build the full-release eval set (lcb_v6 only)")
    # apps/taco only. The default trains on all three graded bands (easy+mid+hard), the split the
    # shipped apps/taco recipes are tuned on. The older easy+mid-train split stays available here:
    # it is the one with a recorded fingerprint, and the one that keeps `hard` out of distribution
    # if you want the transfer measurement rather than in-distribution generalisation.
    p.add_argument("--train-difficulties", nargs="+", metavar="BAND",
                   help="apps/taco: bands to TRAIN on (default: easy mid hard, the split the "
                        "shipped recipes use). Pass `easy mid` to hold `hard` fully out of "
                        "train — the older split, and the one with a recorded fingerprint")
    p.add_argument("--val-difficulties", nargs="+", metavar="BAND",
                   help="apps/taco: bands to hold out for VAL (default: easy mid hard)")
    ns = p.parse_args(argv)

    if ns.list or not ns.dataset:
        for name in available():
            spec = get(name)
            fp = "fingerprinted" if spec.expected_md5 else "no fingerprint yet"
            buildable = "build" if spec.build is not None else "load/convert only"
            print(f"  {name:12s} {buildable:18s} {fp}")
        return 0

    if ns.dataset not in available():
        print(f"unknown dataset {ns.dataset!r}. Registered: {', '.join(available())}",
              file=sys.stderr)
        return 2
    if not ns.outdir:
        p.error("--outdir is required unless --list")

    if ns.check:
        result = check(ns.dataset, ns.outdir,
                       train_difficulties=tuple(ns.train_difficulties)
                       if ns.train_difficulties else None)
        print(json.dumps(result.__dict__ if hasattr(result, "__dict__") else result,
                         indent=2, default=str))
        return 0 if getattr(result, "ok", False) else 1

    if ns.stats:
        # `stats()` reads ONE jsonl; `--outdir` is a directory for every other verb, and this
        # branch passed it straight through, so the invocation on line 6 of this module's own
        # docstring died with `IsADirectoryError`. A build writes several files, so the verb
        # reports each of them — and says which, because per-file EDA is the useful shape
        # (train and val have different difficulty mixes by construction).
        outdir = pathlib.Path(ns.outdir)
        if outdir.is_file():
            files = [outdir]
        elif outdir.is_dir():
            files = sorted(f for f in outdir.glob("*.jsonl") if f.is_file())
        else:
            print(f"error: no such path: {outdir}", file=sys.stderr)
            return 2
        if not files:
            print(f"error: no .jsonl files in {outdir} — build it first "
                  f"(`python -m crusoe.post_training_cookbook.datasets {ns.dataset} --outdir "
                  f"{outdir}`).", file=sys.stderr)
            return 2
        report = {f.name: stats(str(f)) for f in files}
        print(json.dumps(report, indent=2, default=str))
        return 0

    kw = {"eval_all": True} if ns.eval_all else {}
    if ns.train_difficulties:
        kw["train_difficulties"] = tuple(ns.train_difficulties)
    if ns.val_difficulties:
        kw["val_difficulties"] = tuple(ns.val_difficulties)
    if ns.train_difficulties or ns.val_difficulties:
        # The fingerprint in the DatasetSpec describes the DEFAULT build. Say so before the
        # build, not after a confusing `--check` failure: a non-default split is a different
        # corpus, and MANIFEST.json is then its only record of what it was.
        print("note: non-default difficulty bands — this is a DIFFERENT corpus from the one "
              "the recorded fingerprint describes, so `--check` will fail against it by "
              "design. MANIFEST.json records the bands you used.", file=sys.stderr)
    try:
        manifest = build(ns.dataset, ns.outdir, **kw)
    except (DatasetError, NotImplementedError) as e:
        # A wrong option for this dataset is a usage error, not a crash.
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
