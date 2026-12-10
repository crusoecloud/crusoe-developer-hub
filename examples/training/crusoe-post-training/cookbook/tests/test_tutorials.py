"""The tutorials need a live service to run, so these check what can be checked without one:
every code cell parses, every relative path a notebook references exists, and the SDK that
requirements.txt pins is a published release."""
from __future__ import annotations

import importlib.util
import pathlib

TUTORIALS = pathlib.Path(__file__).resolve().parents[1] / "tutorials"


def test_notebooks_parse_and_their_paths_resolve():
    spec = importlib.util.spec_from_file_location("_check_notebooks", TUTORIALS / "_check_notebooks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main() == 0


def test_requirements_pin_the_published_sdk():
    lines = [line.strip() for line in (TUTORIALS / "requirements.txt").read_text().splitlines()]
    pins = [line for line in lines if line.startswith("crusoe-post-training==")]
    assert len(pins) == 1, "requirements.txt must pin exactly one crusoe-post-training release from PyPI"
