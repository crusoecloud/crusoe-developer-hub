"""Dataset-agnostic building blocks: JSONL io, size-ceiling normalisation, verbatim
splitting, manifests, fingerprint verification and EDA stats.

Nothing here knows about a particular dataset; everything that does lives in datasets/.

BYTE CONTRACT — builds are fingerprinted by md5, so `json.dumps(row, ensure_ascii=False)`
over an insertion-ordered dict is part of the contract. Sorting keys or changing
separators invalidates every recorded fingerprint without changing a single problem.

No RNG here: normalisation filters in upstream order and never samples, which is what
makes the md5 check meaningful across nodes.
"""

import hashlib
import json
import os
import sys
from dataclasses import dataclass


class DatasetError(RuntimeError):
    """A build or check failed in a way that must not be papered over."""


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def quiet(msg):
    """Drop-in for `log` when a caller (tests) wants silence."""


# ── JSONL io ───────────────────────────────────────────────────────────────────

def _last_byte(path):
    """The final byte of a file, or b"" when empty. Used to tell the writer's added trailing
    newline apart from one the source really had."""
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    """Stream rows. Blank lines are skipped; a 315 MB val file never lands in RAM at once."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    """Write rows and return the count. See BYTE CONTRACT above."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


# ── Normalisation ──────────────────────────────────────────────────────────────

def _size(v):
    return len(v) if isinstance(v, str) else len(json.dumps(v))


@dataclass
class NormalizeStats:
    problems_in: int = 0
    problems_out: int = 0
    tests_in: int = 0
    tests_out: int = 0
    dropped: tuple = ()

    @property
    def test_retention(self):
        return self.tests_out / self.tests_in if self.tests_in else 1.0


def normalize_label(label, ceiling):
    """Keep every test at or under `ceiling` bytes, in upstream order.

    Order is preserved because reward.py's only order-sensitive path is an UNSEEDED
    random.sample when a problem has more tests than max_test_cases — which sorting cannot
    fix anyway; setting max_test_cases above the split's maximum is the fix.

    If every test exceeds the ceiling the smallest is kept: a problem with no tests is
    silently unscoreable, which is worse than one oversized test.

    Returns (label | None, tests_before, tests_after); None only when there were no tests.
    """
    io = json.loads(label)
    inputs, outputs = io.get("inputs", []), io.get("outputs", [])
    pairs = [(i, o) for i, o in zip(inputs, outputs, strict=False)
             if _size(i) <= ceiling and _size(o) <= ceiling]
    if not pairs:
        if not inputs:
            return None, 0, 0
        pairs = [min(zip(inputs, outputs, strict=False), key=lambda p: _size(p[0]))]
    new_io = {"inputs": [p[0] for p in pairs], "outputs": [p[1] for p in pairs]}
    if "fn_name" in io:
        new_io["fn_name"] = io["fn_name"]
    return json.dumps(new_io), len(inputs), len(pairs)


def normalize_file(src, dst, ceiling, id_field=None, log=log):
    """Apply normalize_label to every row of `src`, writing `dst`.

    Raises DatasetError if a problem ends up with no tests at all — only possible when
    upstream ships one with none, and shipping a short split silently is worse than
    failing the build.
    """
    st = NormalizeStats()
    lost = []
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            st.problems_in += 1
            label, before, after = normalize_label(row["label"], ceiling)
            st.tests_in += before
            if label is None:
                lost.append(str(row.get(id_field, "?")) if id_field else "?")
                continue
            row["label"] = label
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            st.tests_out += after
            st.problems_out += 1
    st.dropped = tuple(lost)
    log(f"  normalize {os.path.basename(src)} @ {ceiling/1e3:.0f}KB: {st.problems_out} problems · "
        f"tests {st.tests_in} -> {st.tests_out} ({100*st.test_retention:.1f} %) · "
        f"{os.path.getsize(src)/1e6:.0f}MB -> {os.path.getsize(dst)/1e6:.0f}MB")
    if lost:
        raise DatasetError(
            f"{len(lost)} problem(s) have no tests at all: {lost}. Fix the data; "
            f"do not ship a short split.")
    return st


def append_verbatim(dst, src):
    """Append `src` to `dst` byte for byte, returning the bytes appended.

    Never re-serialises, and guarantees a trailing newline on `dst` first so the join
    cannot fuse two rows into one unparseable line.
    """
    before = os.path.getsize(dst) if os.path.exists(dst) else 0
    if before:
        with open(dst, "rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                with open(dst, "ab") as a:
                    a.write(b"\n")
    with open(src, "rb") as fin, open(dst, "ab") as fout:
        for chunk in iter(lambda: fin.read(1 << 20), b""):
            fout.write(chunk)
    return os.path.getsize(dst) - before


# ── Splitting ──────────────────────────────────────────────────────────────────

def split_by_difficulty(src, outdir, prefix, buckets=("easy", "mid", "hard"), log=log):
    """Partition `src` by `difficulty`, writing each source line VERBATIM.

    A json round-trip would reorder keys or renormalise escapes and the parts would stop
    concatenating back to the source, so the re-merge is proved by md5 on every build.

    Returns ({bucket: path}, {bucket: count}).
    """
    paths = {b: os.path.join(outdir, f"{prefix}_{b}.jsonl") for b in buckets}
    handles = {b: open(p, "w", encoding="utf-8") for b, p in paths.items()}
    order, counts = [], {b: 0 for b in paths}
    try:
        with open(src, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                d = json.loads(line).get("difficulty")
                if d not in paths:
                    raise DatasetError(
                        f"line {lineno}: difficulty={d!r} not in {sorted(paths)}. "
                        "Refusing to split — an unexpected bucket would silently drop rows "
                        "from the reconstructed aggregate.")
                handles[d].write(line if line.endswith("\n") else line + "\n")
                counts[d] += 1
                order.append(d)
    finally:
        for h in handles.values():
            h.close()

    # Round-trip proof: re-merge in source order, md5 must equal the source's.
    #
    # The parts are written with a trailing newline whether or not the source line had one, so
    # a source whose FINAL line lacks it re-merges to source+"\n" — one byte longer. That is
    # the writer's normalisation showing up in the proof, not a corrupted split, so it is
    # accounted for rather than reported as a mismatch: `append_jsonl` in this module fixes the
    # same missing newline when concatenating, so the input shape is one we already expect.
    # Before this was handled, a corpus with no final newline failed with "split does not
    # re-merge to the source" — pointing the reader at data corruption over a missing byte.
    src_ends_newline = os.path.getsize(src) == 0 or _last_byte(src) == b"\n"
    fh = {b: open(p, encoding="utf-8") for b, p in paths.items()}
    h = hashlib.md5()
    try:
        for i, b in enumerate(order):
            line = fh[b].readline()
            if not src_ends_newline and i == len(order) - 1:
                line = line.rstrip("\n")          # the newline the writer added, not the source's
            h.update(line.encode())
    finally:
        for x in fh.values():
            x.close()
    if h.hexdigest() != md5_file(src):
        raise DatasetError(
            "split does not re-merge to the source. The parts, concatenated in source order, "
            "do not reproduce the source bytes — a row was dropped, reordered or rewritten. "
            "Refusing to continue.")
    log(f"  split: {counts} · round-trip md5 OK")
    return paths, counts


# ── Manifest + fingerprint verification ────────────────────────────────────────

def manifest(outdir, counts=None, constants=None):
    """Record row counts, sizes and md5 of every .jsonl in `outdir`."""
    m = {"counts": counts or {}, "constants": constants or {}, "files": {}}
    for name in sorted(os.listdir(outdir)):
        if name.endswith(".jsonl"):
            p = os.path.join(outdir, name)
            m["files"][name] = {"bytes": os.path.getsize(p), "md5": md5_file(p)}
    return m


@dataclass
class CheckResult:
    ok: bool
    entries: tuple = ()          # (filename, kind, ok, got, want)
    baseline_missing: bool = False

    def report(self):
        lines = []
        for name, kind, ok, got, want in self.entries:
            if kind == "missing":
                lines.append(f"  MISSING  {name}")
                continue
            shown = f"{got:>12,} B" if kind == "bytes" else f"md5 {got}"
            expect = "" if ok else (f"  (expected {want:,})" if kind == "bytes"
                                    else f"  (expected {want})")
            lines.append(f"  {'OK  ' if ok else 'FAIL'}  {name:30s} {shown}{expect}")
        if self.baseline_missing:
            lines.append("  no baseline recorded — paste the fingerprint the build printed "
                         "into the dataset's expected_md5 / expected_bytes")
        else:
            bad = sum(1 for _, _, ok, _, _ in self.entries if not ok)
            lines.append("CHECK PASSED" if not bad else f"CHECK FAILED — {bad} mismatch(es)")
        return "\n".join(lines)


def verify(outdir, expected_bytes, expected_md5, optional_bytes=None, optional_md5=None):
    """Compare an existing build against a recorded fingerprint.

    A mismatch means upstream moved or a build constant was edited — investigate rather
    than overwrite the baseline.

    `optional_*` cover files only some builds produce. Absent is fine; present but wrong
    is not, or an opt-in artefact would be the one file nobody ever checks.
    """
    if not expected_bytes and not expected_md5:
        return CheckResult(ok=False, baseline_missing=True)

    entries = []
    for name, want in expected_bytes.items():
        p = os.path.join(outdir, name)
        if not os.path.exists(p):
            entries.append((name, "missing", False, None, want))
            continue
        got = os.path.getsize(p)
        entries.append((name, "bytes", got == want, got, want))
    for name, want in (optional_bytes or {}).items():
        p = os.path.join(outdir, name)
        if os.path.exists(p):
            got = os.path.getsize(p)
            entries.append((name, "bytes", got == want, got, want))
    for name, want in {**expected_md5, **(optional_md5 or {})}.items():
        p = os.path.join(outdir, name)
        if not os.path.exists(p):
            continue          # required files were already reported by the size pass
        got = md5_file(p)
        entries.append((name, "md5", got == want, got, want))
    return CheckResult(ok=all(e[2] for e in entries), entries=tuple(entries))


# ── EDA ────────────────────────────────────────────────────────────────────────

def _pct(sorted_vals, q):
    if not sorted_vals:
        return 0
    i = min(len(sorted_vals) - 1, int(q * (len(sorted_vals) - 1) + 0.5))
    return sorted_vals[i]


def stats(path):
    """Streaming EDA over a built JSONL; format_stats() renders it.

    The README's EDA numbers come from here, so they are reproducible rather than
    remembered.
    """
    n = 0
    by_difficulty = {}
    by_kind = {"stdin": 0, "functional": 0}
    test_counts, label_bytes, max_test = [], [], 0
    dates = []
    for row in read_jsonl(path):
        n += 1
        by_difficulty[row.get("difficulty", "?")] = by_difficulty.get(row.get("difficulty", "?"), 0) + 1
        label = row["label"]
        label_bytes.append(len(label))
        io = json.loads(label)
        inputs = io.get("inputs", [])
        test_counts.append(len(inputs))
        by_kind["functional" if "fn_name" in io else "stdin"] += 1
        for i in inputs:
            s = _size(i)
            if s > max_test:
                max_test = s
        if row.get("contest_date"):
            dates.append(row["contest_date"])

    test_counts.sort()
    label_bytes.sort()
    return {
        "path": path,
        "problems": n,
        "tests": sum(test_counts),
        "by_difficulty": dict(sorted(by_difficulty.items())),
        "by_kind": by_kind,
        "tests_per_problem": {"min": _pct(test_counts, 0.0), "median": _pct(test_counts, 0.5),
                              "p90": _pct(test_counts, 0.9), "max": _pct(test_counts, 1.0)},
        "label_bytes": {"median": _pct(label_bytes, 0.5), "p90": _pct(label_bytes, 0.9),
                        "max": _pct(label_bytes, 1.0), "total": sum(label_bytes)},
        "max_single_test_bytes": max_test,
        "contest_date_range": [min(dates), max(dates)] if dates else None,
    }


def format_stats(s):
    def mb(b):
        return f"{b/1e6:,.1f} MB"

    lines = [
        f"{os.path.basename(s['path'])}",
        f"  problems              {s['problems']:,}",
        f"  tests                 {s['tests']:,}",
        f"  by difficulty         {s['by_difficulty']}",
        f"  by kind               {s['by_kind']}",
        f"  tests/problem         min {s['tests_per_problem']['min']} · "
        f"median {s['tests_per_problem']['median']} · p90 {s['tests_per_problem']['p90']} · "
        f"max {s['tests_per_problem']['max']}",
        f"  label bytes           median {mb(s['label_bytes']['median'])} · "
        f"p90 {mb(s['label_bytes']['p90'])} · max {mb(s['label_bytes']['max'])}",
        f"  largest single test   {mb(s['max_single_test_bytes'])}",
    ]
    if s["contest_date_range"]:
        lines.append(f"  contest_date range    {s['contest_date_range'][0]} .. "
                     f"{s['contest_date_range'][1]}")
    return "\n".join(lines)
