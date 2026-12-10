"""Structural check on the tutorials: every cell parses, every referenced path exists.

Executing them needs a service, so CI cannot. What it CAN catch is the class of breakage
that moving these files around produces — a wheel or file path that no longer resolves at
the notebook's depth, which is exactly what happened when they were copied into this repo.
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
# Relative paths only. `data/...` is not checked: prepare_data.py builds it on first run and
# nothing under it is committed.
REFERENCE = re.compile(r"""["'(](\.{1,2}/[\w./-]+)""")


def main() -> int:
    problems: list[str] = []
    notebooks = sorted(HERE.glob("*.ipynb"))
    if not notebooks:
        print("no notebooks found — the glob is wrong, not the notebooks", file=sys.stderr)
        return 2

    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text())
        for i, cell in enumerate(nb["cells"]):
            source = "".join(cell["source"])
            if cell["cell_type"] == "code":
                body = "\n".join(l for l in source.splitlines() if not l.lstrip().startswith(("%", "!")))
                try:
                    ast.parse(body)
                except SyntaxError as exc:
                    problems.append(f"{nb_path.name} cell {i}: {exc}")
            for ref in REFERENCE.findall(source):
                if not (HERE / ref).exists():
                    problems.append(f"{nb_path.name} cell {i}: {ref} does not exist "
                                    f"relative to {HERE.name}/")
        print(f"  {nb_path.name}: {len(nb['cells'])} cells")

    for p in problems:
        print(f"FAIL {p}", file=sys.stderr)
    print(f"\n{len(notebooks)} notebooks, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
