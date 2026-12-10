"""The `ifeval` extra must cover everything the vendored grader imports.

WHY THIS EXISTS. `scoring/ifevalg/` was vendored into this package, which made its dependencies this
package's dependencies — and none of them were declared. A wheel built from a clean checkout
installed fine and then raised `ModuleNotFoundError: langdetect` three frames inside
`_registry`, on the first row it tried to grade.

The same class of failure had already happened one level down: langdetect and nltk were
hand-installed in a driver venv, nothing declared them, and a `uv sync` removed them
mid-experiment. Moving the registry in here re-created it at the package level.

So: read the imports out of the vendored source and require the extra to cover them. A
static list would drift the moment a checker grows an import.
"""

import ast
import pathlib
import sys
import tomllib  # stdlib from 3.11; this package targets 3.11+

import pytest

#: the cookbook package root -- tests/ sits beside src/ and pyproject.toml, so both are one
#: level up from this file.
ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "src/crusoe/post_training_cookbook"

#: import name -> distribution name, where they differ.
DIST = {"absl": "absl-py"}
#: Not declarable as a wheel dependency: `ifbench` is git-only, so `_registry` raises an
#: actionable ImportError naming the pinned install command instead. Asserted below.
UNDECLARABLE = {"ifbench"}


def _third_party_imports(*paths):
    """Top-level names imported by the given files, minus stdlib and the `crusoe` namespace (self, the SDK)."""
    found = set()
    for path in paths:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return {m for m in found
            if m not in sys.stdlib_module_names and m != "crusoe"}


def _extra(name):
    with open(ROOT / "pyproject.toml", "rb") as fh:
        cfg = tomllib.load(fh)
    reqs = cfg["project"]["optional-dependencies"][name]
    # "langdetect==1.0.9" -> "langdetect"
    return {r.split("=")[0].split(">")[0].split("<")[0].split("[")[0].strip() for r in reqs}


GRADER_FILES = sorted(PKG.glob("scoring/ifevalg/*.py")) + [PKG / "scoring/ifeval.py"]


def test_the_grader_files_are_where_this_test_thinks_they_are():
    assert len(GRADER_FILES) >= 4, f"only found {GRADER_FILES} — the registry moved"


@pytest.mark.parametrize("module", sorted(_third_party_imports(*GRADER_FILES) - UNDECLARABLE))
def test_every_grader_import_is_in_the_ifeval_extra(module):
    declared = _extra("ifeval")
    assert DIST.get(module, module) in declared, (
        f"the vendored grader imports {module!r} but the `ifeval` extra declares "
        f"{sorted(declared)}. A wheel installed with [ifeval] would raise "
        f"ModuleNotFoundError on the first row it grades — which is not a scoring failure "
        f"but looks like one, because a missing checker dependency reads as a violated "
        f"constraint.")


def test_the_extra_declares_nothing_the_grader_does_not_import():
    """An extra that over-declares is a slower install and a claim nobody checks."""
    needed = {DIST.get(m, m) for m in _third_party_imports(*GRADER_FILES)}
    stray = _extra("ifeval") - needed
    assert not stray, f"`ifeval` declares {sorted(stray)}, which the grader never imports"


def test_ifbench_is_deliberately_not_declared():
    """It is not on PyPI, so it cannot be a wheel dependency. The guarantee is that the
    failure is actionable instead — asserted here so the message cannot quietly rot."""
    assert "ifbench" not in _extra("ifeval")
    src = (PKG / "scoring/ifeval.py").read_text()
    assert "git+https://github.com/allenai/IFBench@" in src, (
        "the ifbench ImportError must name the pinned install command; an unpinned grader "
        "silently changes which constraints are checkable")


def test_the_ifevalg_import_error_names_the_extra():
    src = (PKG / "scoring/ifeval.py").read_text()
    assert "crusoe-post-training-cookbook[ifeval]" in src, (
        "a bare ModuleNotFoundError three frames inside _registry is what this replaced")
