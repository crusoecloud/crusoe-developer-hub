"""What a dataset has to provide to plug into the loader.

A dataset module fills in a DatasetSpec and calls register(); adding one means writing a
module under datasets/, with no change to core.py.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

_REGISTRY = {}


@dataclass(frozen=True)
class DatasetSpec:
    """One dataset's plug-in.

    name            registry key, and the value written to each row's `source`
    load            () -> iterable of RAW upstream records (fetch/decompress only)
    convert         (raw record) -> canonical row, or None if unusable
    build           (outdir, **kw) -> manifest dict; composes core.py primitives into
                    this dataset's recipe (which splits, which ceilings, what order)
    card            the name of the dataset card documenting it, including its lane
                    subfolder, e.g. "crusoe/apps-taco.md". Required — a dataset nobody documented is a
                    dataset nobody can judge — and enforced by
                    test_every_registered_dataset_names_a_card.
    expected_bytes  {filename: size} fingerprint of a known-good build; {} if none yet
    expected_md5    {filename: md5} likewise
    optional_bytes  fingerprints for files only some builds produce. Verified when
    optional_md5    present, ignored when absent.

    load/convert are separate on purpose: convert is pure and therefore unit-testable
    without touching the network or a 4 GB shard cache.
    """

    name: str
    load: Callable
    convert: Callable
    card: str = ""
    build: Callable = None
    expected_bytes: dict = field(default_factory=dict)
    expected_md5: dict = field(default_factory=dict)
    optional_bytes: dict = field(default_factory=dict)
    optional_md5: dict = field(default_factory=dict)


def register(spec, overwrite=False):
    if spec.name in _REGISTRY and not overwrite:
        raise ValueError(f"dataset {spec.name!r} is already registered")
    _REGISTRY[spec.name] = spec
    return spec


def get(name):
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown dataset {name!r}; registered: {sorted(_REGISTRY) or '(none)'}") from None


def available():
    return sorted(_REGISTRY)
