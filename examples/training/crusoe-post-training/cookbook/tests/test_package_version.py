"""The package's declared version and its build metadata must agree.

They did not: pyproject.toml went to 0.2.0 for the client/server split while
`__init__.__version__` stayed at 0.1.0. Nothing caught it, because nothing read both.

Why it matters beyond tidiness: tracking.py reports the cookbook version to whichever backend a
run logs to, so a wrong `__version__` attributes a run to code that never produced it — the same
class of error the verification records exist to prevent, arriving through the one file no record
cites.
"""
from __future__ import annotations

import pathlib
import re

import pytest

cookbook = pytest.importorskip("crusoe.post_training_cookbook")

_PYPROJECT = (pathlib.Path(cookbook.__file__).parents[3]
              / "pyproject.toml")


def test_dunder_version_matches_pyproject():
    if not _PYPROJECT.is_file():          # installed as a wheel, not from the tree
        pytest.skip(f"no pyproject next to the package ({_PYPROJECT})")
    declared = re.search(r'^version = "([^"]+)"', _PYPROJECT.read_text(), re.M)
    assert declared, f"{_PYPROJECT} declares no version"
    assert cookbook.__version__ == declared.group(1), (
        f"__init__.__version__ is {cookbook.__version__!r} but pyproject.toml says "
        f"{declared.group(1)!r}. Bump both, or a run's logged version names code that did not "
        f"produce it.")
