"""Importing this package registers every dataset the CRUSOE lane builds.

Adding one: write a module here that builds a DatasetSpec and calls register(), then import
it below. Nothing in core.py or registry.py changes.
"""

from . import (  # noqa: F401  (imported for the register() side effect)
    apps_taco,
    gsm8k,
    guess_number,
    humaneval,
    if_multi,
    lcb_v6,
)
