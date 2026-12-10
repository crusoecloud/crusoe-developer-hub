"""IFEvalG constraint checkers, vendored from allenai/open-instruct.

Source: https://github.com/allenai/open-instruct  @ e6c3044aa6201c8bfa4573c1b03142af599e730d
Path:   open_instruct/IFEvalG/{instructions,instructions_registry,instructions_util}.py

Why vendored rather than installed: open-instruct is not on PyPI and a git install pulls the full
training stack. Only these three modules are needed, and they are what `allenai/IF_multi_constraints_upto5`
was generated against -- without them 82% of that dataset is silently graded 0 (see
scoring/ifeval.py, which carries the measured coverage table).

WHERE THIS SITS. Under `scoring/`, with the one module that imports it (`scoring/ifeval.py`),
because that is what it is: grading code for one task family. It is NOT a dataset source --
no DatasetSpec, no load/convert/build -- and `datasets/sources/if_multi.py` never imports it:
the builder writes the STRING "ifevalg" into each row's label, and the two meet only at grade
time, when ifeval.py resolves that name to this registry. The licence boundary is carried by
NOTICE, which names these three paths, and by each file's own Apache-2.0 header -- not by
sitting at the package root.
"""
